import os
import io
import hashlib
from googleapiclient.discovery import build
from google.oauth2 import service_account
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

class DriveManager:
    def __init__(self, credentials_info, cache_dir=".cache"):
        self.cache_dir = cache_dir
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)
            
        # Авторизация
        SCOPES = ['https://www.googleapis.com/auth/drive']
        creds = service_account.Credentials.from_service_account_info(
            credentials_info, scopes=SCOPES
        )
        self.service = build('drive', 'v3', credentials=creds)

    def _get_cache_path(self, drive_path_parts):
        """Создает уникальный путь в кэше на основе иерархии пути."""
        full_path = "/".join(drive_path_parts)
        # Используем хеш пути, чтобы избежать проблем с символами в именах файлов
        file_hash = hashlib.md5(full_path.encode()).hexdigest()
        return os.path.join(self.cache_dir, f"{file_hash}_{drive_path_parts[-1]}")

    def get_or_create_folder(self, folder_name, parent_id='root'):
        """Ищет папку или создает её, если она отсутствует."""
        query = (f"name='{folder_name}' and '{parent_id}' in parents and "
                 f"mimeType='application/vnd.google-apps.folder' and trashed=false")
        results = self.service.files().list(q=query, fields="files(id, name)").execute()
        files = results.get('files', [])
        
        if files:
            return files[0]['id']
        else:
            file_metadata = {
                'name': folder_name,
                'mimeType': 'application/vnd.google-apps.folder',
                'parents': [parent_id]
            }
            folder = self.service.files().create(body=file_metadata, fields='id').execute()
            return folder.get('id')

    def _resolve_path(self, drive_path_parts):
        """Проходит по дереву папок и возвращает ID родительской папки для конечного файла."""
        parent_id = 'root'
        for folder in drive_path_parts[:-1]:
            parent_id = self.get_or_create_folder(folder, parent_id)
        return parent_id

    def upload_file(self, local_path, drive_path_parts):
        """Загружает файл, перезаписывая существующий, если он есть."""
        parent_id = self._resolve_path(drive_path_parts)
        filename = drive_path_parts[-1]

        # 1. Ищем, существует ли уже такой файл в этой папке
        query = f"name='{filename}' and '{parent_id}' in parents and trashed=false"
        results = self.service.files().list(q=query, fields="files(id)").execute()
        files = results.get('files', [])

        media = MediaFileUpload(local_path, resumable=True)

        if files:
            # Файл существует: обновляем его (update)
            file_id = files[0]['id']
            return self.service.files().update(
                fileId=file_id,
                media_body=media
            ).execute()
        else:
            # Файл не найден: создаем новый (create)
            file_metadata = {'name': filename, 'parents': [parent_id]}
            return self.service.files().create(
                body=file_metadata,
                media_body=media,
                fields='id'
            ).execute()

    def download_file(self, drive_path_parts):
        """Скачивает файл и кэширует его в .cache. Возвращает локальный путь."""
        cache_path = self._get_cache_path(drive_path_parts)
        
        # Если файл уже есть в кэше, возвращаем путь к нему
        if os.path.exists(cache_path):
            return cache_path
        
        # Иначе находим ID файла на Диске
        parent_id = self._resolve_path(drive_path_parts)
        query = f"name='{drive_path_parts[-1]}' and '{parent_id}' in parents and trashed=false"
        results = self.service.files().list(q=query, fields="files(id)").execute()
        
        if not results.get('files'):
            raise FileNotFoundError(f"Файл {'/'.join(drive_path_parts)} не найден на диске.")
            
        file_id = results['files'][0]['id']
        
        # Скачиваем файл в кэш
        request = self.service.files().get_media(fileId=file_id)
        with io.FileIO(cache_path, 'wb') as fh:
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            while done is False:
                status, done = downloader.next_chunk()
        
        return cache_path

from neurorhs.io import load_pytree, save_pytree

class PyTreeManager(DriveManager):
    def _split_path(self, path):
        return path.strip('/')

    def load_pytree(self, path, to_jax=False):
        path_parts = self._split_path(path)
        # Скачиваем (или берем из кэша)
        local_path = self.download_file(path_parts)
        return load_pytree(local_path, to_jax=to_jax)

    def save_pytree(self, tree, path):
        path_parts = self._split_path(path)
        # Получаем путь внутри .cache, куда мы сохраним дерево перед загрузкой
        cache_path = self._get_cache_path(path_parts)
        print(cache_path)
        
        # Сохраняем локально в кэш
        save_pytree(tree, cache_path)
        
        # Отправляем на диск
        self.upload_file(cache_path, path_parts)
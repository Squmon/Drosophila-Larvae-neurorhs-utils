__CACHE_DIR_NAME = '.data'

def set_cache_dir(name):
    global __CACHE_DIR_NAME
    __CACHE_DIR_NAME = name


def get_cache_dir():
    global __CACHE_DIR_NAME
    return __CACHE_DIR_NAME

# creating cache directore __CACHE_DIR_NAME

def get_iclamp(start, end, amplitude):
    return lambda state, ds_dt, t: amplitude * (t > start) * (t < end)
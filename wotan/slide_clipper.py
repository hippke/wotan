import numpy as np
from wotan.helpers import as_float


def clipit(data, low, high, method, center, *, index=None):
    """Clip a whole segment, or one sample of an already cleaned float window."""

    # For the center point, take the median (if center_code==0), else the mean
    if center == 'median':
        mid = np.nanmedian(data)
    else:
        mid = np.nanmean(data)
    if index is None:
        data = np.nan_to_num(np.asarray(data, dtype=float), nan=np.nan)

    if method == 'mad':
        cutoff = np.nanmedian(np.abs(data - mid))
    else:
        cutoff = np.nanstd(data)

    # Clip values high (low) times the threshold (in MAD or STDEV)
    if index is not None:
        diff = data[index] - mid
        if diff > high * cutoff or diff < -low * cutoff:
            return np.nan
        return data[index]

    diff = data - mid
    data[diff > high * cutoff] = np.nan
    data[diff < -low * cutoff] = np.nan
    return data


def slide_clip(time, data, window_length, low=3, high=3, method=None, center=None):
    """Sliding time-windowed outlier clipper.

    Each sample is compared with the middle point and the scatter of the window
    centred on its own time stamp; ``time`` must be sorted (ascending).

    Parameters
    ----------
    time : array-like
        Time values. Samples whose time is masked or not finite are ignored, and
        returned as NaN.
    data : array-like
        Flux values for every time point. Masked or non-finite samples are treated as NaN.
    window_length : float
        The length of the filter window in units of ``time`` (usually days)
    low : float or int
        Lower bound factor of clipping. Default is 3.
    high : float or int
        Lower bound factor of clipping. Default is 3.
    method : ``mad`` (median absolute deviation; default) or ``std`` (standard deviation)
        Outliers more than ``low`` and ``high`` times the ``mad`` (or the ``std``) from
        the middle point are clipped
    center : ``median`` (default) or ``mean``
        Method to determine the middle point

    Returns
    -------

    clipped : array-like
        Input array with clipped elements replaced by ``NaN`` values.
    """

    if method is None:
        method = 'mad'
    if center is None:
        center = 'median'
    if method not in ('mad', 'std'):
        raise ValueError("method must be 'mad' or 'std'")
    if center not in ('median', 'mean'):
        raise ValueError("center must be 'median' or 'mean'")

    if hasattr(time, 'jd'):  # astropy Time, e.g. from lightkurve
        time = time.jd
    time = as_float(time)
    data = as_float(data)
    data[~np.isfinite(data)] = np.nan

    # Samples without a valid time can not be placed in any window
    valid = np.isfinite(time)
    if not valid.all():
        clipped_data = np.full(len(time), np.nan)
        if valid.any():
            clipped_data[valid] = slide_clip(
                time[valid], data[valid], window_length, low, high, method, center)
        return clipped_data

    idx_start = 0
    idx_end = 0
    size = len(time)
    half_window = window_length / 2
    clipped_data = np.full(size, np.nan)
    for i in range(size):
        # Window centred on time[i]: all samples with
        # time[i] - window_length/2 <= time < time[i] + window_length/2.
        # Nice style would be:
        #   idx_start = numpy.argmax(time >= time[i] - window_length/2)
        #   idx_end = numpy.argmax(time >= time[i] + window_length/2)
        # But that's too slow (factor 10). Instead, we write:
        while time[idx_start] < time[i] - half_window:
            idx_start += 1
        while idx_end < size and time[idx_end] < time[i] + half_window:
            idx_end += 1
        # Sample i is clipped (or kept) by the statistics of its own window only
        clipped_data[i] = clipit(
            data[idx_start:max(idx_end, i + 1)], low, high, method, center,
            index=i - idx_start)
    return clipped_data

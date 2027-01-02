"""``slide_clip``: sliding time-windowed outlier clipper (documented behaviour that
does not depend on the method/center keyword mix-up of BUG-006 or the end effect
of BUG-007; those are in test_bug_regressions.py)."""
import numpy as np
import pytest

from wotan import slide_clip


def lc(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 20, n)
    return t, 1 + rng.normal(0, 1e-3, n)


def test_output_has_input_length_and_input_is_untouched():
    t, f = lc()
    f0 = f.copy()
    out = slide_clip(t, f, window_length=1.0)
    assert out.shape == f.shape
    np.testing.assert_array_equal(f, f0)


def test_clipped_points_are_nan_and_the_rest_keep_their_values():
    t, f = lc()
    f = f.copy()
    f[300] += 0.05
    f[600] -= 0.05
    out = slide_clip(t, f, window_length=1.0, low=3, high=3)
    assert np.isnan(out[300]) and np.isnan(out[600])
    kept = ~np.isnan(out)
    np.testing.assert_array_equal(out[kept], f[kept])
    # the default cut is 3 x MAD (= ~2 sigma): ~5 % of Gaussian noise is clipped
    assert kept.sum() > 0.9 * len(f)


def test_high_and_low_thresholds_act_on_their_own_side():
    t, f = lc()
    f = f.copy()
    f[300] += 0.05
    f[600] -= 0.05
    only_high = slide_clip(t, f, window_length=1.0, low=1e6, high=3)
    only_low = slide_clip(t, f, window_length=1.0, low=3, high=1e6)
    assert np.isnan(only_high[300]) and not np.isnan(only_high[600])
    assert np.isnan(only_low[600]) and not np.isnan(only_low[300])


def test_looser_thresholds_clip_fewer_points():
    t, f = lc()
    tight = np.isnan(slide_clip(t, f, 1.0, low=2, high=2)).sum()
    loose = np.isnan(slide_clip(t, f, 1.0, low=5, high=5)).sum()
    assert loose <= tight


def test_clipping_is_local_not_global():
    # A step in level must not cause the points of the upper plateau to be clipped
    t = np.linspace(0, 20, 1000)
    f = np.where(t < 10, 1.0, 1.5) + np.random.default_rng(1).normal(0, 1e-3, 1000)
    out = slide_clip(t, f, window_length=1.0, low=8, high=8)  # 8 x MAD = 5.4 sigma
    away = (np.abs(t - 10) > 1.0) & (t < 19.5)
    assert not np.isnan(out[away]).any()


def test_std_clipping_preserves_missing_flux():
    t = np.arange(6.0)
    flux = np.array([1.0, 1.0, np.nan, 1.0, 1.0, 1.0])
    out = slide_clip(t, flux, window_length=20.0, method='std')
    np.testing.assert_array_equal(out, flux)


@pytest.mark.parametrize("method", ["std", "mad"])
@pytest.mark.parametrize("center", ["mean", "median"])
def test_infinite_flux_is_missing_and_does_not_hide_outlier(method, center):
    flux = np.array([1., 1.1, np.inf, 1.2, 12., 1.05, -np.inf, .95, 1., 1.1])
    original = flux.copy()
    time = np.arange(len(flux), dtype=float)
    options = dict(window_length=40., high=2, method=method, center=center)
    expected = slide_clip(time, np.where(np.isfinite(flux), flux, np.nan), **options)
    assert np.isnan(expected[[2, 4, 6]]).all()
    np.testing.assert_array_equal(slide_clip(time, flux, **options), expected)
    np.testing.assert_array_equal(flux, original)


def test_integer_flux_can_be_clipped_to_nan():
    t = np.arange(6.0)
    flux = np.array([1, 1, 8, 1, 1, 1])
    out = slide_clip(t, flux, window_length=20.0)
    np.testing.assert_array_equal(out, [1, 1, np.nan, 1, 1, 1])


def test_masked_flux_matches_nan_without_changing_input():
    t = np.arange(6.0)
    flux = np.ma.array([1, 2, 3, 4, 5, 6], mask=[0, 0, 1, 0, 0, 0])
    expected = [1, 2, np.nan, 4, 5, 6]
    for method in ('mad', 'std'):
        out = slide_clip(t, flux, window_length=20.0, method=method)
        np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(flux.data, [1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(flux.mask, [0, 0, 1, 0, 0, 0])


@pytest.mark.parametrize('method', ['mad', 'std'])
@pytest.mark.parametrize('bad', [0, 300, 999])  # first, inner and last sample
def test_invalid_time_only_loses_its_own_sample(method, bad):
    t, f = lc()
    f[500] += 0.05
    mask = np.zeros(len(t), dtype=bool)
    mask[bad] = True
    expected = np.full(len(t), np.nan)
    expected[~mask] = slide_clip(t[~mask], f[~mask], 1.0, method=method)
    t_nan = np.where(mask, np.nan, t)
    for time in (np.ma.array(t, mask=mask), t_nan):
        out = slide_clip(time, f, 1.0, method=method)
        np.testing.assert_array_equal(out, expected)
    assert np.isnan(expected[500]) and np.isfinite(expected).sum() > 0.9 * len(t)


def test_no_valid_time_gives_all_nan():
    t, f = lc(n=10)
    out = slide_clip(np.ma.array(t, mask=True), f, 1.0)
    assert out.shape == f.shape and np.isnan(out).all()


def test_astropy_time_is_accepted():
    Time = pytest.importorskip('astropy.time').Time
    t, f = lc()
    f[300] += 0.05
    # 0.99 d: no sample sits on a window edge, where round-off in the JD would decide
    out = slide_clip(Time(t + 2459000, format='jd'), f, 0.99)
    np.testing.assert_array_equal(out, slide_clip(t, f, 0.99))


def centred_window_reference(t, f, window_length, low, high, method, center):
    """Each sample is judged against its own window only: the samples with
    t_i - w/2 <= t < t_i + w/2 (brute force)."""
    out = np.full(len(t), np.nan)
    for i in range(len(t)):
        w = f[(t >= t[i] - window_length / 2) & (t < t[i] + window_length / 2)]
        mid = np.nanmedian(w) if center == 'median' else np.nanmean(w)
        scale = np.nanmedian(np.abs(w - mid)) if method == 'mad' else np.nanstd(w)
        d = f[i] - mid
        if -low * scale <= d <= high * scale:
            out[i] = f[i]
    return out


@pytest.mark.parametrize('method', ['mad', 'std'])
@pytest.mark.parametrize('center', ['median', 'mean'])
def test_each_sample_is_judged_by_the_window_centred_on_it(method, center):
    # A step in level: points just before the step must be judged with their own
    # window (half low, half high), not with a window centred w/2 later.
    rng = np.random.default_rng(3)
    t = np.linspace(0, 10, 501)
    f = np.where(t < 5.0, 1.0, 1.05) + rng.normal(0, 1e-4, len(t))
    f[[100, 300, 400]] += 0.01  # isolated outliers
    out = slide_clip(t, f, window_length=1.0, low=3, high=3, method=method, center=center)
    ref = centred_window_reference(t, f, 1.0, 3, 3, method, center)
    np.testing.assert_array_equal(out, ref)
    assert np.isnan(out[[100, 300, 400]]).all()


def test_two_samples_are_not_lost():
    out = slide_clip(np.array([0.0, 1.0]), np.array([1.0, 1.0]), window_length=5.0)
    np.testing.assert_array_equal(out, [1.0, 1.0])

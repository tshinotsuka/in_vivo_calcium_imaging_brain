"""Synthetic tests for the Suite2p-defaults handling in run_suite2p_series.py.

No Suite2p, no data: a nested dict stands in for suite2p 1.1's settings
default, with the values `default_ops()` reported on syrah (2026-12-07).
"""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_suite2p_series import (  # noqa: E402
    apply_overrides, build_parser, check_device_smoothing, effective_registration)

S2P_DEFAULT = {
    "torch_device": None,
    "tau": 1.0,
    "registration": {
        "nonrigid": True,
        "maxregshift": 0.1,
        "smooth_sigma_time": 0,
        "two_step_registration": False,
        "do_bidiphase": False,
        "nonrigid_settings": {"block_size": [128, 128], "snr_thresh": 1.2,
                              "maxregshiftNR": 5},
    },
}


def run(argv):
    args = build_parser().parse_args(["--dataset", "x"] + argv)
    s = copy.deepcopy(S2P_DEFAULT)
    over = apply_overrides(s, args)
    return s, over, effective_registration(s)


def test_no_arguments_keeps_suite2p_defaults():
    s, over, eff = run([])
    assert over == {}
    assert s == S2P_DEFAULT
    assert eff["smooth_sigma_time"] == 0
    assert eff["nonrigid"] is True
    assert eff["two_step_registration"] is False


def test_defaults_pass_the_cuda_check():
    _, _, eff = run([])
    assert check_device_smoothing(eff, cuda_available=True) is None


def test_cuda_with_smoothing_is_refused():
    _, _, eff = run(["--torch-device", "cuda", "--smooth-sigma-time", "1"])
    assert check_device_smoothing(eff, cuda_available=True) is not None


def test_auto_device_with_smoothing_is_refused_when_gpu_present():
    _, _, eff = run(["--smooth-sigma-time", "1"])
    assert check_device_smoothing(eff, cuda_available=True) is not None
    assert check_device_smoothing(eff, cuda_available=False) is None


def test_cpu_with_smoothing_is_allowed():
    _, _, eff = run(["--torch-device", "cpu", "--smooth-sigma-time", "1"])
    assert check_device_smoothing(eff, cuda_available=True) is None


def test_boolean_flags_can_be_switched_off_and_on():
    _, over, eff = run(["--no-nonrigid", "--two-step", "--no-do-bidiphase"])
    assert eff["nonrigid"] is False
    assert eff["two_step_registration"] is True
    assert over == {"registration.nonrigid": False,
                    "registration.two_step_registration": True,
                    "registration.do_bidiphase": False}


def test_block_size_goes_into_nonrigid_group():
    s, over, eff = run(["--block-size", "32", "32"])
    assert s["registration"]["nonrigid_settings"]["block_size"] == [32, 32]
    assert "block_size" not in s["registration"]
    assert eff["block_size"] == [32, 32]
    assert list(over) == ["registration.block_size"]


def test_flat_layout_without_nonrigid_group():
    args = build_parser().parse_args(["--dataset", "x", "--block-size", "48", "48"])
    s = {"registration": {"nonrigid": True}}
    apply_overrides(s, args)
    assert s["registration"]["block_size"] == [48, 48]


def test_pilot_reproduction_records_every_departure():
    # sk28 (Sep 2026): cuda, rigid, two-step, bidiphase, no smoothing
    _, over, eff = run(["--torch-device", "cuda", "--no-nonrigid", "--two-step",
                        "--do-bidiphase", "--smooth-sigma-time", "0", "--tau", "0.5"])
    assert check_device_smoothing(eff, cuda_available=True) is None
    assert set(over) == {"torch_device", "tau", "registration.nonrigid",
                         "registration.two_step_registration",
                         "registration.do_bidiphase",
                         "registration.smooth_sigma_time"}

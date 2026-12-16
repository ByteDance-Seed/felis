# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

import argparse
import signal

from felis.configs import GlobalKeys
from felis.utils import mkdir_and_get_filepath
from felis.utils.setup_logger import setup_logger


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--cfg", type=str, nargs="*", default=[])
    ap.add_argument("--tkv", type=str, nargs="*", default=[])
    return ap


def _handle_termination_signal(signum, _frame):
    raise KeyboardInterrupt(f"Received signal {signum}")


def mainfunc(argv: list[str], protocol_mainfunc, protocol_test_mainfunc) -> None:
    args = _build_parser().parse_args(argv)

    gk = GlobalKeys()
    for icfg in args.cfg:
        gk.update_by_cfg(icfg)
    for itkv in args.tkv:
        gk.update_by_tkv(itkv)
    gk.check()

    ext = ".tss.log"
    newlog = mkdir_and_get_filepath(basedir=None, dirname=gk.dir.trj, filename=gk.filename.stem, ext=ext)
    logger = setup_logger(newlog)
    previous_sigterm_handler = signal.signal(signal.SIGTERM, _handle_termination_signal)

    try:
        if args.test:
            protocol_test_mainfunc(gk)
        else:
            protocol_mainfunc(gk)
    except Exception as e:
        logger.error(e)
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm_handler)


if __name__ == "__main__":
    from felis.protocols.tss.main_tss import mainfunc as _protocol_mainfunc
    from felis.protocols.tss.main_tss import test_mainfunc as _protocol_test_mainfunc
    mainfunc(None, _protocol_mainfunc, _protocol_test_mainfunc)

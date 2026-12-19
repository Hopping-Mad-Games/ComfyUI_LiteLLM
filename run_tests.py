"""Run offline tests with provider stubs."""
import sys

if __name__ == "__main__":
    import pytest
    import numpy
    import socket

    def offline(*args, **kwargs):
        raise RuntimeError("Offline suite cannot connect to providers")

    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = offline
    sys.path.insert(0, "tests/_stubs")
    raise SystemExit(pytest.main(["tests", "-q", *sys.argv[1:]]))

"""Warm ``boltz predict`` server: keep the model, compiled graphs and kernels resident.

``boltz serve`` starts a process that answers ``boltz predict`` requests over a
Unix socket. The ``boltz`` launcher forwards ``predict`` to it when the
``BOLTZ_SERVER`` environment variable names that socket, so a warm request skips
interpreter and library start-up, checkpoint loading, moving the weights to the
GPU and first-call compilation. Requests run one at a time, in the client's
working directory, and produce the same outputs as a cold ``boltz predict``
with the same arguments (the server replays the CPU RNG advance of model
construction, so seeded runs are bit-identical).

The client side of this module imports only the standard library.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import struct
import sys
from pathlib import Path

SERVER_ENV_VAR = "BOLTZ_SERVER"
# Environment variables that change what a prediction computes. A request is
# refused if these differ between the client and the server process.
_ENV_PREFIXES = ("BOLTZ_", "PYTORCH_")
# Set by libraries inside the process (Lightning sets the NVML check at import).
_ENV_IGNORED = {SERVER_ENV_VAR, "PYTORCH_NVML_BASED_CUDA_CHECK"}

_HEADER = struct.Struct("!cI")  # kind (b"O" stdout, b"E" stderr, b"X" exit code), length/code


def default_socket() -> Path:
    return Path.home() / ".boltz" / "serve.sock"


def _model_env(env) -> dict[str, str]:  # noqa: ANN001
    return {
        k: v
        for k, v in env.items()
        if k.startswith(_ENV_PREFIXES) and k not in _ENV_IGNORED
    }


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("boltz server closed the connection")
        buf += chunk
    return bytes(buf)


# The server's settings, captured before heavy imports can modify os.environ.
_STARTUP_ENV = _model_env(os.environ)

# --------------------------------------------------------------------- client


class ServerUnavailable(OSError):
    """No server accepted the connection."""



def request(argv: list[str], path: str | os.PathLike) -> int:
    """Send ``boltz <argv>`` to the server at ``path``; relay its output; return its exit code."""
    msg = {"argv": list(argv), "cwd": os.getcwd(), "env": _model_env(os.environ)}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        try:
            sock.connect(str(path))
        except OSError as e:
            raise ServerUnavailable(f"{path}: {e.strerror or e}") from e
        sock.sendall(json.dumps(msg).encode() + b"\n")
        while True:
            kind, n = _HEADER.unpack(_recv_exact(sock, _HEADER.size))
            if kind == b"X":
                return n
            data = _recv_exact(sock, n)
            stream = sys.stdout if kind == b"O" else sys.stderr
            stream.buffer.write(data)
            stream.flush()


def launch() -> None:
    """Console entry point: forward ``predict`` to a warm server if one is configured."""
    path = os.environ.get(SERVER_ENV_VAR)
    if path and len(sys.argv) > 1 and sys.argv[1] == "predict":
        try:
            sys.exit(request(sys.argv[1:], path))
        except ServerUnavailable as e:
            print(
                f"{SERVER_ENV_VAR}: no boltz server is listening at {e} "
                "(start one with `boltz serve`, or unset the variable).",
                file=sys.stderr,
            )
            sys.exit(1)
    from boltz.main import cli

    if len(sys.argv) > 1 and sys.argv[1] == "predict" and _fast_exit_enabled():
        try:
            cli.main()
        except SystemExit as e:
            _fast_exit(e.code)
        _fast_exit(0)
    sys.exit(cli())


FAST_EXIT_ENV_VAR = "BOLTZ_FAST_EXIT"


def _fast_exit_enabled() -> bool:
    return os.environ.get(FAST_EXIT_ENV_VAR, "1").strip().lower() not in ("0", "false", "off")


def _fast_exit(code: object) -> None:
    """Exit after a finished CLI run without tearing down the interpreter.

    Interpreter finalization after a prediction (thousands of modules and the
    model's objects) takes ~0.4 s. All outputs are written and closed by then,
    so run the atexit handlers, flush the standard streams and leave.
    Set BOLTZ_FAST_EXIT=0 for a normal interpreter shutdown.
    """
    import atexit

    if code is None:
        status = 0
    elif isinstance(code, int):
        status = code
    else:  # sys.exit("message") semantics
        print(code, file=sys.stderr)
        status = 1
    try:
        atexit._run_exitfuncs()  # noqa: SLF001
    finally:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:  # noqa: BLE001, S110
                pass
        os._exit(status)


# --------------------------------------------------------------------- server


class _SocketStream:
    """Text stream that forwards writes to the client as framed messages."""

    def __init__(self, sock: socket.socket, kind: bytes) -> None:
        self.sock, self.kind = sock, kind
        self.broken = False

    def write(self, text: str | bytes) -> int:
        if text and not self.broken:
            data = text if isinstance(text, bytes) else text.encode("utf-8", "replace")
            try:
                self.sock.sendall(_HEADER.pack(self.kind, len(data)) + data)
            except OSError:
                self.broken = True  # client went away; finish the job quietly
        return len(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False

    @property
    def encoding(self) -> str:
        return "utf-8"


def _run_request(msg: dict, out, err) -> int:  # noqa: ANN001
    import contextlib
    import traceback

    import click

    from boltz.main import cli

    mismatch = sorted(
        set(_model_env(msg["env"]).items()) ^ set(_STARTUP_ENV.items())
    )
    if mismatch:
        keys = sorted({k for k, _ in mismatch})
        err.write(
            "boltz server: this request's environment differs from the server's in "
            f"{', '.join(keys)}; start a server with the same settings.\n"
        )
        return 2
    cwd = os.getcwd()
    try:
        os.chdir(msg["cwd"])
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                cli.main(args=msg["argv"], prog_name="boltz", standalone_mode=False)
            except click.exceptions.Exit as e:
                return e.exit_code
            except click.ClickException as e:
                e.show(file=err)
                return e.exit_code
            except click.exceptions.Abort:
                err.write("Aborted!\n")
                return 1
            except SystemExit as e:
                return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
            except Exception:  # noqa: BLE001
                err.write(traceback.format_exc())
                return 1
        return 0
    finally:
        os.chdir(cwd)


class _FreshProcessInputs:
    """Run one request's input processing in a fresh spawned process.

    The worker is started ahead of time (imports done) and replaced after every
    request, so each request sees RDKit's start-up RNG state, as a cold CLI run
    does. The Python, NumPy and CPU torch RNG states are carried into the worker
    and back, and the worker's output is relayed to the request's streams.
    """

    def __init__(self) -> None:
        import multiprocessing

        self.pool = multiprocessing.get_context("spawn").Pool(
            1, initializer=_input_worker_init, maxtasksperchild=1
        )

    def __call__(self, process, data: list) -> list:  # noqa: ANN001
        from boltz import main as boltz_main

        out, err, errors, states = self.pool.apply(
            _input_worker_run, (process, data, boltz_main._rng_states())  # noqa: SLF001
        )
        sys.stdout.write(out)
        sys.stderr.write(err)
        boltz_main._set_rng_states(states)  # noqa: SLF001
        return errors

    def close(self) -> None:
        self.pool.terminate()


def _input_worker_init() -> None:
    # Pay the imports of input processing before a request arrives.
    import boltz.data.parse.a3m
    import boltz.data.parse.csv
    import boltz.data.parse.fasta
    import boltz.data.parse.yaml
    import boltz.main  # noqa: F401


def _input_worker_run(process, data: list, states: tuple):  # noqa: ANN001, ANN202
    import contextlib
    import io

    from boltz import main as boltz_main

    boltz_main._set_rng_states(states)  # noqa: SLF001
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        errors = boltz_main._process_sequentially(process, data)  # noqa: SLF001
    return out.getvalue(), err.getvalue(), errors, boltz_main._rng_states()  # noqa: SLF001


def serve(path: str | os.PathLike, warmup: list[str] | None = None) -> None:
    """Answer ``boltz predict`` requests on a Unix socket until interrupted."""
    from boltz import main as boltz_main

    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(str(path))
        except OSError:
            path.unlink()  # stale socket from a previous server
        else:
            probe.close()
            raise RuntimeError(f"a boltz server is already listening on {path}")

    def stop(signum, frame):  # noqa: ANN001, ARG001
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    boltz_main.enable_model_cache()
    inputs = _FreshProcessInputs()
    boltz_main._INPUT_RUNNER = inputs  # noqa: SLF001
    server = None
    try:
        if warmup:
            print(f"boltz server: warming up with `boltz {' '.join(warmup)}`", file=sys.stderr)
            msg = {"argv": warmup, "cwd": os.getcwd(), "env": _STARTUP_ENV}
            code = _run_request(msg, sys.stdout, sys.stderr)
            if code:
                raise RuntimeError(f"warm-up prediction failed with exit code {code}")
        old_umask = os.umask(0o177)  # socket readable/writable by this user only
        try:
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(str(path))
        finally:
            os.umask(old_umask)
        server.listen(8)
        print(f"boltz server: listening on {path} (set {SERVER_ENV_VAR}={path})", file=sys.stderr)
        while True:
            conn, _ = server.accept()
            with conn:
                try:
                    line = bytearray()
                    while not line.endswith(b"\n"):
                        chunk = conn.recv(65536)
                        if not chunk:
                            raise ConnectionError("client closed before sending a request")
                        line += chunk
                    msg = json.loads(line)
                except (ConnectionError, ValueError) as e:
                    print(f"boltz server: bad request: {e}", file=sys.stderr)
                    continue
                code = _run_request(msg, _SocketStream(conn, b"O"), _SocketStream(conn, b"E"))
                try:
                    conn.sendall(_HEADER.pack(b"X", code & 0xFFFFFFFF))
                except OSError:
                    pass
    except KeyboardInterrupt:
        print("boltz server: stopped", file=sys.stderr)
    finally:
        if server is not None:
            server.close()
            path.unlink(missing_ok=True)
        boltz_main._INPUT_RUNNER = None  # noqa: SLF001
        inputs.close()

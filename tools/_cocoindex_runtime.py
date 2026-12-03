"""Provider operations run by the CocoIndex environment's own Python."""

from contextlib import closing
import json
from pathlib import Path
import sys


def configure_project(
    root: Path, include_patterns: list[str], exclude_patterns: list[str]
) -> bool:
    from cocoindex_code.settings import load_project_settings, save_project_settings

    settings = load_project_settings(root)
    if (
        settings.include_patterns == include_patterns
        and settings.exclude_patterns == exclude_patterns
    ):
        return False
    settings.include_patterns = include_patterns
    settings.exclude_patterns = exclude_patterns
    save_project_settings(root, settings)
    return True


def exchange_with_daemon(expected_pid: str | None = None) -> bool:
    from cocoindex_code import __version__, client

    if expected_pid is not None:
        try:
            if client.daemon_pid_path().read_text().strip() != expected_pid:
                return False
        except OSError:
            return False
    try:
        with closing(
            client.Client(
                client.daemon_socket_path(), family=client.connection_family()
            )
        ) as connection:
            connection.send_bytes(
                client.encode_request(client.HandshakeRequest(version=__version__))
            )
            response = client.decode_response(connection.recv_bytes())
            if not (
                isinstance(response, client.HandshakeResponse)
                and response.ok
                and response.daemon_version == __version__
            ):
                return False
            if expected_pid is None:
                return True
            connection.send_bytes(client.encode_request(client.StopRequest()))
            stopped = client.decode_response(connection.recv_bytes())
            return isinstance(stopped, client.StopResponse) and stopped.ok
    except (EOFError, OSError, RuntimeError):
        return False


def main(argv: list[str]) -> int:
    action, *operands = argv
    if action == "configure":
        result = configure_project(Path.cwd(), *json.loads(operands[0]))
    elif action == "handshake":
        result = exchange_with_daemon()
    elif action == "stop":
        result = exchange_with_daemon(expected_pid=operands[0])
    else:
        raise ValueError(f"Unknown CocoIndex provider operation: {action}")
    return 0 if result else 3


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

"""Optional Python audit guard for offline demonstration verification."""
import ipaddress
import sys


def guard():
    def allow(host):
        if host is None or host in ("localhost", b"localhost"):
            return True
        try:
            return ipaddress.ip_address(host.decode() if isinstance(host, bytes) else host).is_loopback
        except ValueError:
            return False

    def audit(event, args):
        if event == "socket.connect":
            address = args[1]
            if isinstance(address, tuple) and not allow(address[0]):
                raise RuntimeError(f"External connections are blocked: {address[0]}")
        if event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyname_ex"}:
            if not allow(args[0]):
                raise RuntimeError(f"External DNS is blocked: {args[0]}")
    sys.addaudithook(audit)

"""Integration tests for the nginx service."""

import socket
import ssl

import httpx
from hamcrest import equal_to, is_not
from pytest_xdocker.docker import docker
from pytest_xdocker.retry import retry


def test_nginx_redirects_http_to_https(nginx_service):
    """The nginx service should redirect HTTP to HTTPS."""
    response = httpx.get(f"http://{nginx_service.ip}/api/health")

    assert response.status_code == 301
    assert response.headers["location"] == f"https://{nginx_service.ip}/api/health"


def test_nginx_status(nginx_service):
    """The nginx service should expose its status on the internal port."""
    response = httpx.get(f"http://{nginx_service.ip}:8080/nginx_status")

    assert response.status_code == 200
    assert "Active connections" in response.text


def test_nginx_proxies_api(nginx_client):
    """The nginx service should proxy /api/ to the backend, which isn't running."""
    response = nginx_client.get("/api/health")

    assert response.status_code == 502


def test_nginx_proxies_health(nginx_client):
    """The nginx service should proxy /health to the backend, which isn't running."""
    response = nginx_client.get("/health")

    assert response.status_code == 502


def test_nginx_sets_hsts_with_preload(nginx_client):
    """The nginx service should send a preload-eligible HSTS header."""
    response = nginx_client.get("/api/health")

    assert (
        response.headers["strict-transport-security"]
        == "max-age=31536000; includeSubDomains; preload"
    )


def test_nginx_sets_content_security_policy(nginx_client):
    """The nginx service should send a Content-Security-Policy header."""
    response = nginx_client.get("/api/health")

    assert "default-src 'self'" in response.headers["content-security-policy"]


def test_nginx_omits_deprecated_xss_protection(nginx_client):
    """The nginx service should not send the deprecated X-XSS-Protection header."""
    response = nginx_client.get("/api/health")

    assert "x-xss-protection" not in response.headers


def test_nginx_accepts_proxy_protocol(nginx_service):
    """The nginx service should serve HTTPS after a PROXY protocol header on 8443."""
    context = ssl.create_default_context()
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    with socket.create_connection((nginx_service.ip, 8443), timeout=10) as sock:
        sock.sendall(b"PROXY TCP4 203.0.113.7 127.0.0.1 12345 8443\r\n")
        with context.wrap_socket(sock) as tls:
            tls.sendall(b"GET /api/health HTTP/1.1\r\nHost: test.local\r\nConnection: close\r\n\r\n")
            status_line = tls.recv(1024).split(b"\r\n")[0]

    assert status_line == b"HTTP/1.1 502 Bad Gateway"


def _served_cert(ip):
    context = ssl._create_unverified_context()  # noqa: S323
    with socket.create_connection((ip, 443), timeout=10) as sock, context.wrap_socket(sock) as tls:
        return tls.getpeercert(binary_form=True)


def test_nginx_reloads_on_cert_change(nginx_service, certbot_service):
    """nginx should pick up a rotated certificate without a Docker-socket signal."""
    before = _served_cert(nginx_service.ip)

    # Overwrite the served certificate directly on the shared volume, bypassing
    # the deploy-hook, so only the in-container watcher can trigger the reload.
    rotate = (
        "openssl req -x509 -newkey rsa:2048 -nodes -days 1 "
        "-subj /CN=rotated.test.local "
        "-keyout /etc/letsencrypt/live/privkey.pem "
        "-out /etc/letsencrypt/live/fullchain.pem"
    )
    docker.exec_(certbot_service.name).with_command("sh", "-c", rotate).execute()

    retry(_served_cert, nginx_service.ip).until(is_not(equal_to(before)))

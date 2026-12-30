"""Service fixtures for docker compose integration tests."""

import httpx
import pytest
from pytest_xdocker.compose import ComposeServer
from pytest_xdocker.docker import docker
from yarl import URL

from tarachat.testing.http import HTTPSession


@pytest.fixture(scope="session")
def compose_env(compose_project_name):
    """Environment variables for the services."""
    return {
        "COMPOSE_PROJECT_NAME": compose_project_name,
        "BORG_PASSPHRASE": "test",
        "SERVER_HOSTNAME": "test.local",
        "CERT_SELF_SIGNED": "1",
        "CERT_RELOAD_INTERVAL": "1",
    }


@pytest.fixture(scope="session")
def backend_service(compose_server):
    """Backend service fixture."""
    server = compose_server("Application startup complete")
    with server.run("backend") as service:
        yield service


@pytest.fixture(scope="session")
def api_session(backend_service):
    """HTTP session connected to the backend API."""
    url = URL.build(scheme="http", host=backend_service.ip, port=8000)
    return HTTPSession(url)


@pytest.fixture(scope="session")
def borgmatic_service(compose_server):
    """Borgmatic service fixture, backing up to the borgmatic-repository volume."""
    server = compose_server("crond: crond")
    with server.run("borgmatic") as service:
        # Like its cron command, since borgmatic-init only runs before the backend.
        docker.exec_(service.name).with_command("borgmatic", "repo-create", "--encryption", "repokey-blake2").execute()
        yield service


class NoDepsComposeServer(ComposeServer):
    """Compose server that doesn't start the service dependencies."""

    def prepare_func(self, controldir):
        data = super().prepare_func(controldir)
        return data._replace(args=data.args.with_optionals("--no-deps"))


@pytest.fixture(scope="session")
def certbot_service(compose_server):
    """Certbot service fixture, with a self-signed dev cert."""
    server = compose_server("Ready")
    with server.run("certbot") as service:
        yield service


@pytest.fixture(scope="session")
def nginx_service(certbot_service, compose_server):
    """Nginx service fixture.

    Skips the backend and ollama dependencies, which need an nvidia runtime.
    """
    server = NoDepsComposeServer("start worker process", **compose_server.keywords)
    with server.run("nginx") as service:
        yield service


@pytest.fixture
def nginx_client(nginx_service):
    """Client to the nginx service fixture, over the self-signed dev cert."""
    base_url = f"https://{nginx_service.ip}"
    with httpx.Client(base_url=base_url, timeout=5.0, verify=False) as client:  # noqa: S501
        yield client

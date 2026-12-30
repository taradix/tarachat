"""Integration tests for the borgmatic service."""

from subprocess import PIPE, STDOUT

import pytest
from pytest_xdocker.docker import docker


def borgmatic(service, *args):
    """Run borgmatic in the service."""
    return docker.exec_(service.name).with_command("borgmatic", *args).execute()


def sqlite(service, sql):
    """Run SQL on documents.db from the service."""
    return docker.exec_(service.name).with_command("sqlite3", "/backup/backend-data/documents.db", sql).execute()


def run_with_docs(compose_server, *command):
    """Run a command in a new borgmatic container, with backend-docs writable, like the README's restore."""
    return (
        compose_server("crond: crond")
        .compose(docker)
        .run("borgmatic")
        .with_remove()
        .with_optionals("--no-deps", "--volume", "backend-docs:/backup/backend-docs", "--entrypoint", command[0])
        .with_command(*command[1:])
        .execute(stdout=PIPE, text=True)
    )


def test_borgmatic_restore_database(borgmatic_service):
    """Restoring the latest archive should bring back a deleted document row."""
    sqlite(
        borgmatic_service,
        "CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, content TEXT);"
        "INSERT OR REPLACE INTO documents VALUES ('restore-test', 'content');",
    )
    borgmatic(borgmatic_service, "create")
    sqlite(borgmatic_service, "DELETE FROM documents WHERE id = 'restore-test'")

    borgmatic(borgmatic_service, "restore", "--repository", "volume", "--archive", "latest")

    assert sqlite(borgmatic_service, "SELECT content FROM documents WHERE id = 'restore-test'").strip() == "content"


def test_borgmatic_restore_document(borgmatic_service, compose_server):
    """Extracting the latest archive should bring back a deleted uploaded document."""
    run_with_docs(compose_server, "sh", "-c", "echo content > /backup/backend-docs/restore-test.pdf")
    borgmatic(borgmatic_service, "create")
    run_with_docs(compose_server, "rm", "/backup/backend-docs/restore-test.pdf")

    run_with_docs(
        compose_server,
        "borgmatic", "extract", "--repository", "volume", "--archive", "latest", "--path", "backup", "--destination", "/",
    )

    assert run_with_docs(compose_server, "cat", "/backup/backend-docs/restore-test.pdf").stdout == "content\n"


@pytest.fixture(scope="module")
def archived_paths(borgmatic_service):
    """Paths in a new archive."""
    borgmatic(borgmatic_service, "create")
    return borgmatic(borgmatic_service, "list", "--archive", "latest", "--format", "{path}{NL}").splitlines()


def test_borgmatic_archives_database_dump(archived_paths):
    """The latest archive should contain the dump of documents.db."""
    assert any(p.endswith("/sqlite_databases/localhost/documents") for p in archived_paths)


def test_borgmatic_finds_latest_archive_from_a_new_container(archived_paths, compose_server):
    """A new container, like after a deploy, should find the archives of the previous one."""
    result = (
        compose_server("crond: crond")
        .compose(docker)
        .run("borgmatic")
        .with_remove()
        .with_command("borgmatic", "list", "--archive", "latest", "--format", "{path}{NL}")
        .execute(stdout=PIPE, stderr=STDOUT, text=True)
    )

    assert "backup/backend-data" in result.stdout.splitlines()

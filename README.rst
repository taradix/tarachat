TaraChat
========

.. image:: https://github.com/taradix/tarachat/actions/workflows/test.yml/badge.svg
   :target: https://github.com/taradix/tarachat/actions/workflows/test.yml
   :alt: Test

Chatbot that answers questions from uploaded documents.

It retrieves the passages of the uploaded text and PDF documents that match
a question, answers with the language model set by ``OLLAMA_MODEL``, served
by `Ollama <https://ollama.com>`_, and cites the documents it used.

Setup
-----

The host needs at least 8GB of RAM for the model and 3GB of disk to download
it. The first start takes 5-15 minutes to download it.

Copy ``.env.example`` to ``.env`` and fill in the values:

.. code-block:: text

    cp .env.example .env

Issue the first certificate, as described in `taracert
<https://github.com/taradix/taracert#first-certificate>`_.

Deploy:

.. code-block:: text

    make deploy

Backups
-------

`Borgmatic <https://torsion.org/borgmatic/>`_ backs up the uploaded documents,
``documents.db``, and the vector store, since the backend doesn't rebuild it
from ``documents.db`` on its own.

It backs up before the backend starts, and every night at ``BORGMATIC_HOUR``
(01:00 by default) in ``TZ``, to the ``borgmatic-repository`` volume and, in
production, to two other hosts. It keeps archives for 7 days, 4 weeks and 6
months. They're encrypted with ``BORG_PASSPHRASE``, so keep a copy of it, and
of ``.env``, somewhere safe.

On nibbler, ``.env`` sets the passphrase and the two other hosts' repositories:

.. code-block:: text

    BORG_PASSPHRASE=<long random string>
    BORGMATIC_REPOSITORY_LOCAL=ssh://root@192.168.86.20:2222/repositories/nibbler/tarachat
    BORGMATIC_REPOSITORY_OFFSITE=ssh://root@morbo.taram.ca:2222/repositories/nibbler/tarachat

To restore, stop the backend, restore ``documents.db``, the documents and the
vector store, then start the backend again:

.. code-block:: text

    docker compose stop nginx backend
    docker compose exec borgmatic borgmatic restore --repository volume --archive latest
    docker compose run --rm --no-deps \
        --volume backend-docs:/backup/backend-docs \
        --entrypoint borgmatic borgmatic \
        extract --repository volume --archive latest --path backup --destination /
    docker compose start backend nginx

Monitoring
----------

The stack runs a Prometheus that nibbler's taraprobe federates. The Jetson
metrics (temperatures, GPU load, memory) come from `jetson-exporter
<https://github.com/GDWR/jetson_exporter>`_, which runs on the host because it
reads the host's ``tegrastats``. Install it once on the Jetson:

.. code-block:: bash

   wget https://github.com/GDWR/jetson_exporter/releases/download/v0.3.1/jetson-exporter_0.3.1_arm64.deb
   sudo dpkg -i jetson-exporter_0.3.1_arm64.deb
   rm jetson-exporter_0.3.1_arm64.deb

Development
-----------

Build and start the whole stack with a self-signed certificate:

.. code-block:: bash

   CERT_SELF_SIGNED=1 docker compose up -d --build

The app is then at https://localhost, and the API docs at
https://localhost/api/docs.

Or run the backend and the frontend on their own:

.. code-block:: bash

   cd backend
   uv sync
   uv run uvicorn tarachat.app:app --reload

.. code-block:: bash

   cd frontend
   npm install
   npm run dev       # proxies /api to the backend above, on localhost:8000

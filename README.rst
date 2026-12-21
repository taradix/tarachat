TaraChat
========

.. image:: https://github.com/taradix/tarachat/actions/workflows/test.yml/badge.svg
   :target: https://github.com/taradix/tarachat/actions/workflows/test.yml
   :alt: Test

Chatbot that answers questions from uploaded documents.

It retrieves the passages of the uploaded text and PDF documents that match
a question, answers with `CroissantLLM <https://huggingface.co/croissantllm>`_,
and cites the documents it used.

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


Contributing
------------

See `how to contribute <https://github.com/taradix/.github/blob/main/docs/CONTRIBUTING.md>`_.

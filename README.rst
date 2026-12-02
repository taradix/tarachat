TaraChat - RAG Chatbot
======================

A full-stack chatbot application implementing **Retrieval-Augmented Generation (RAG)**.

Features
--------

- **Backend**: FastAPI-based REST API with RAG implementation
- **Frontend**: React + TypeScript chat interface with modern UI
- **Vector Store**: FAISS for efficient similarity search
- **Document Upload**: Add text documents or PDF files to enhance knowledge base
- **PDF Support**: Automatic text extraction from PDF files with metadata
- **Source Citations**: View which documents informed each response
- **Real-time Status**: Monitor system health and model loading
- **Containerized**: Docker Compose for easy deployment

Quick Start
-----------

.. code-block:: bash

   # Build the images from source and start the application
   make dev

   # Wait for "RAG system initialized successfully" in logs
   docker compose -f compose.yml -f compose.test.yml -f compose.dev.yml logs -f backend

**Access the application:**

- Frontend: https://localhost
- API Documentation: https://localhost/api/docs

**First startup takes 5-15 minutes** to download the CroissantLLM model (~3GB).

Prerequisites
-------------

- Docker and Docker Compose
- At least 8GB RAM (for running the LLM)
- ~3GB disk space for model downloads

Monitoring
----------

The stack runs a Prometheus on port 9090 that taramonit federates. The Jetson
metrics (temperatures, GPU load, memory) come from `jetson-exporter
<https://github.com/GDWR/jetson_exporter>`_, which runs on the host because it
reads the host's ``tegrastats``. Install it once on the Jetson:

.. code-block:: bash

   wget https://github.com/GDWR/jetson_exporter/releases/download/v0.3.1/jetson-exporter_0.3.1_arm64.deb
   sudo dpkg -i jetson-exporter_0.3.1_arm64.deb
   rm jetson-exporter_0.3.1_arm64.deb

Technology Stack
----------------

Backend
~~~~~~~

- **FastAPI** - Modern Python web framework
- **CroissantLLM** - French-optimized language model
- **LangChain** - RAG orchestration
- **FAISS** - Vector similarity search
- **PyPDF2** - PDF text extraction
- **uv** - Dependency management

Frontend
~~~~~~~~

- **React 19** - UI framework
- **TypeScript** - Type safety
- **Vite** - Fast build tool
- **Axios** - HTTP client

Key Commands
------------

.. code-block:: bash

   # Start application
   docker compose up -d

   # View logs
   docker compose logs -f

   # Stop application
   docker compose down

   # Clean everything (including data)
   docker compose down -v

Or use the Makefile:

.. code-block:: bash

   make deploy       # Deploy the images CI published for the checked-out commit
   make undeploy     # Stop
   make dev          # Build from source and start in development mode
   make clean        # Clean all

Example Usage
-------------

Chat with the Bot
~~~~~~~~~~~~~~~~~

.. code-block:: bash

   curl -X POST https://localhost/api/chat \
     -H "Content-Type: application/json" \
     -d '{"message": "Parle-moi de Paris"}'

Upload a Document
~~~~~~~~~~~~~~~~~

.. code-block:: bash

   curl -X POST https://localhost/api/documents \
     -H "Content-Type: application/json" \
     -d '{
       "content": "Your document text here",
       "metadata": {"title": "Example"}
     }'

Development
-----------

Backend
~~~~~~~

.. code-block:: bash

   cd backend
   uv sync
   uv run uvicorn tarachat.app:app --reload

Frontend
~~~~~~~~

.. code-block:: bash

   cd frontend
   npm install
   npm run dev       # proxies /api to the backend above, on localhost:8000

How RAG Works
-------------

1. Documents are chunked and converted to embeddings
2. User queries retrieve relevant document chunks
3. CroissantLLM generates responses using retrieved context
4. Sources are cited with each response

Troubleshooting
---------------

**Model takes too long to load**: First download takes 10-15 minutes

**Out of memory**: Ensure 8GB RAM available, close other applications

**Connection refused**: Wait for both containers to start, check logs

**Frontend can't connect**: Verify both services running with ``docker compose ps``

Resources
---------

- `CroissantLLM on Hugging Face <https://huggingface.co/croissantllm>`_
- `FastAPI Documentation <https://fastapi.tiangolo.com/>`_
- `LangChain Documentation <https://python.langchain.com/>`_

License
-------

This project is provided as-is for educational and demonstration purposes.

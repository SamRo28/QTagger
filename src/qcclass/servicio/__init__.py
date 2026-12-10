"""Live inference (phase 19): ``qcclass servir`` answers ``POST /v1/analyze`` with the same
JSON as a gallery circuit of the final demo export (``circuito.schema.json``).

* :mod:`~qcclass.servicio.configuracion`: the settings (``configs/servicio.yaml``).
* :mod:`~qcclass.servicio.errores`: the errors of the API, with code, message and HTTP status.
* :mod:`~qcclass.servicio.qasm`: reading an uploaded OpenQASM 2 or 3 file safely.
* :mod:`~qcclass.servicio.estado`: the unknown detector and the size limits, built once from
  the dataset and kept in a small file so that a server does not need the dataset.
* :mod:`~qcclass.servicio.analisis`: the analysis itself, with the models loaded once.
* :mod:`~qcclass.servicio.trabajadores`: worker processes, with a time limit that really stops.
* :mod:`~qcclass.servicio.api`: the FastAPI application.

The uploaded circuits are never stored nor written to the logs (only fingerprint, size and
times), and no part of the service reads the test set nor the unknown circuits.
"""

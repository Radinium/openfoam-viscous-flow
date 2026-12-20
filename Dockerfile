# OpenFOAM (ESI/OpenCFD) v2412 + Python/Jupyter for the notebooks.
FROM opencfd/openfoam-default:2412

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv python3-pip \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /work
EXPOSE 8888
# The image's entrypoint sources the OpenFOAM environment first.
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--no-browser", "--allow-root", "--notebook-dir=/work"]

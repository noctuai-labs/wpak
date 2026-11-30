FROM nvcr.io/nvidia/pytorch:21.12-py3
LABEL org.opencontainers.image.licenses="AGPL-3.0-only"
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install ffmpeg libsm6 libxext6  -y
RUN pip install opencv-python==4.5.5.64
RUN pip install dotmap
RUN pip install tqdm cython pycocotools seaborn imutils

COPY ./ ./
RUN cd har/torch2trt && python setup.py install --plugins
RUN cd har && python setup.py install
RUN cd har/trt-pose && python setup.py install
RUN cd yolov5_v6_1_nms_labeling && python setup.py install

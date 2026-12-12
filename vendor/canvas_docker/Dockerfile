# Match the pinned Canvas development runtime and its existing gem volumes.
# Upstream's application Dockerfile also installs the browser build toolchain.
FROM instructure/ruby-passenger:3.4-jammy

ENV CANVAS_RAILS=8.0 \
    GEM_HOME=/home/docker/.gem/3.4 \
    BUNDLE_APP_CONFIG=/home/docker/.bundle
ENV PATH="${GEM_HOME}/bin:${PATH}"

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential curl git libicu-dev libidn11-dev libxmlsec1-dev \
       postgresql-client-14 python3-lxml python-is-python3 tzdata unzip \
    && rm -rf /var/lib/apt/lists/*

USER docker
RUN mkdir -p "$GEM_HOME" "$BUNDLE_APP_CONFIG" \
    && gem install --no-document bundler -v 2.6.7

# Docker copies these permissions into new named volumes at first mount.
USER root
RUN install -d -o docker -g docker /workspace/vendor/canvas-lms/log /workspace/vendor/canvas-lms/tmp
USER docker

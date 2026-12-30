FROM debian:trixie-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ make
WORKDIR /app
COPY Makefile ./
COPY src src
RUN make -j2 build/server

FROM debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/* && useradd --system engine
WORKDIR /app
COPY --from=build /app/build/server build/server
COPY web web
USER engine
EXPOSE 8080
ENTRYPOINT ["build/server"]
CMD ["models/SmolLM2-360M-Instruct", "--host", "0.0.0.0"]

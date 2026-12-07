"""Interactive demo of the BladeDigitalTwin real-time monitoring loop."""

from bladetwin.digital_twin import BladeDigitalTwin


def main() -> None:
    twin = BladeDigitalTwin(stress=420.0, fillet_r=0.5, temp_delta=80.0)
    telemetry_stream = [
        (1000, 1.10, 0.98),
        (5000, 1.25, 0.95),
        (10000, 1.40, 0.92),
        (15000, 1.55, 0.90),
    ]

    for cycles, strain, freq in telemetry_stream:
        state = twin.ingest(cycles=cycles, strain=strain, freq=freq)
        print(f"Cycles={cycles:>5} -> {state}")


if __name__ == "__main__":
    main()

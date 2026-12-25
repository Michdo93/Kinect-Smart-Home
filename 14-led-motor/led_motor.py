"""LED-Signale und Motor ausprobieren; nach jeder Fahrt die Raumlage neu rechnen (Kapitel 14)."""

from kinectsmarthome import cli
from kinectsmarthome.feedback import SIGNALS, Feedback
from kinectsmarthome.geometry import RoomTransform, tilt_from_accel


def wait_motor(src, frames, settle=0.5):
    """Bilder holen, bis der Motorwinkel eine halbe Sekunde stillsteht."""
    last, since, b = None, None, None
    for b in frames:
        m = src.motion()
        if m is None:
            continue
        if last is not None and abs(m.tilt_deg - last) < 0.25:
            since = since if since is not None else b.t
            if b.t - since >= settle:
                return m
        else:
            since = None
        last = m.tilt_deg
    return src.motion()


def main():
    p = cli.parser(__doc__, video=False)
    p.add_argument("--demo", action="store_true", help="alle Signale und drei Motorstellungen")
    p.add_argument("--signal", choices=sorted(SIGNALS))
    p.add_argument("--neigung", type=float, help="Motor auf diesen Winkel")
    p.add_argument("--hoehe", type=float, default=1.0, help="Höhe der Kinect (m)")
    args = p.parse_args()
    with cli.open_source(args) as src:
        frames = src.bundles()
        next(frames)
        log = []
        fb = Feedback(lambda c: (src.set_led(c), log.append(c)))
        names = list(SIGNALS) if args.demo else ([args.signal] if args.signal else [])
        for name in names:
            fb.signal(name)
            print(f"Signal {name:<6} -> LED {SIGNALS[name][0]}")
            for _ in range(3):
                next(frames)
        if args.demo:
            fb.signal("ok")
            print("...")
        targets = [-15, 0, 15] if args.demo else ([args.neigung] if args.neigung is not None else [])
        for deg in targets:
            src.set_tilt(deg)
            m = wait_motor(src, frames)
            tilt, roll = tilt_from_accel(m.accel)
            room = RoomTransform.from_tilt(args.hoehe, tilt, roll)
            print(f"Motor auf {deg:+3.0f}°: Motor {m.tilt_deg:+.0f}°, Sensor: Neigung {tilt:+5.1f}°, "
                  f"Schräglage {roll:+.1f}°  -> Raumlage neu: Blick {room.tilt_deg:+.1f}° "
                  "gegen die Waagerechte")
        if hasattr(src, "led_history"):
            print("LED-Verlauf (Simulator): " + ", ".join(src.led_history))


if __name__ == "__main__":
    main()

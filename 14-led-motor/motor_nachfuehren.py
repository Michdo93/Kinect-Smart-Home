"""Kinect neigen, bis eine Person ganz im Bild ist – zum Einrichten (Kapitel 14)."""

from kinectsmarthome import cli
from kinectsmarthome.config import load_config
from kinectsmarthome.geometry import RoomTransform, tilt_from_accel
from kinectsmarthome.joints import J
from kinectsmarthome.skeleton import TRACKED, SkeletonTracker

STEP = 4.0          # Grad je Fahrt
WAIT = 2.0          # Sekunden nach jeder Fahrt
MARGIN = 12         # Pixel Abstand zum Bildrand


def main():
    p = cli.parser(__doc__, video=False)
    p.add_argument("--start", type=float, help="Simulator: Anfangsneigung des Motors")
    p.add_argument("--hoehe", type=float, default=1.0, help="Höhe der Kinect (m)")
    p.add_argument("--max-fahrten", type=int, default=8)
    args = p.parse_args()
    cfg = load_config(args.config)
    kw = {"tilt": args.start} if args.sim and args.start is not None else {}
    with cli.open_source(args, **kw) as src:
        if args.start is not None and not args.sim:
            src.set_tilt(args.start)
        tracker, next_check, moves, tilt_cmd = None, 0.0, 0, None
        for b in src.bundles():
            m = src.motion() or b.motion
            tilt, roll = tilt_from_accel(m.accel)
            room = RoomTransform.from_tilt(args.hoehe, tilt, roll)
            if tracker is None:
                tracker = SkeletonTracker(room, cfg, src.intrinsics)
            tracker.builder.room = room
            sks = tracker.update(b)
            if b.t < next_check - 1e-3:
                continue
            tilt_cmd = m.tilt_deg if tilt_cmd is None else tilt_cmd
            sk = sks[0] if sks else None
            h = src.intrinsics.height
            head_ok = sk is not None and sk.states[J.HEAD] == TRACKED and sk.px[J.HEAD][1] >= MARGIN
            feet_ok = sk is not None and all(sk.states[j] == TRACKED and sk.px[j][1] < h - MARGIN
                                             for j in (J.FOOT_LEFT, J.FOOT_RIGHT))
            if not head_ok:
                tilt_cmd += STEP
                print(f"t={b.t:4.1f} s  Kopf nicht im Bild -> Motor auf {tilt_cmd:+.0f}°")
            elif not feet_ok and sk.px[J.HEAD][1] > 60:
                tilt_cmd -= STEP
                print(f"t={b.t:4.1f} s  Füße abgeschnitten -> Motor auf {tilt_cmd:+.0f}°")
            else:
                print(f"t={b.t:4.1f} s  Person ganz im Bild (Kopf bei Zeile {sk.px[J.HEAD][1]:.0f}). "
                      f"Neue Raumlage: Neigung {tilt:+.1f}° – Kopf jetzt {sk[J.HEAD][1]:.2f} m hoch")
                break
            moves += 1
            if moves > args.max_fahrten:
                print("Aufgegeben: zu viele Fahrten.")
                break
            src.set_tilt(tilt_cmd)
            next_check = b.t + WAIT


if __name__ == "__main__":
    main()

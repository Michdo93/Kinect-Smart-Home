"""Probelauf ohne openHAB: Was würde das Profil aus jedem Ereignis machen? (Kapitel 23)"""

import os

from kinectsmarthome import cli
from kinectsmarthome.config import load_config, repo_path
from kinectsmarthome.profile import Profile
from kinectsmarthome.service import KinectService, open_audio_for


def describe(op):
    if op.kind == "feedback":
        return f"feedback led {op.item}"
    return f"{op.kind} {op.item} {op.value}".rstrip()


def main():
    p = cli.parser(__doc__)
    p.add_argument("--profil")
    p.add_argument("--level", action="store_true", help="auch dimmen:level zeigen")
    args = p.parse_args()
    cfg = load_config(args.config or os.environ.get("KINECT_CONFIG"))
    profile = Profile.load(repo_path(args.profil or cfg.get("profile")))
    used = set()

    def on_events(events):
        for e in events:
            if e.kind == "level" and not args.level:
                continue
            ops = profile.handle(e)
            used.update(profile.keys_for(e))
            label = e.key + (f" ({e.value})" if e.value not in (None, "") and
                             not isinstance(e.value, str) else "")
            print(f"t={e.t:6.2f}  {label:<34} " + ("; ".join(describe(o) for o in ops) or "–"))

    with cli.open_source(args) as src:
        svc = KinectService(cfg, src, open_audio_for(args, cfg), on_events=on_events)
        svc.run()
    never = [k for k in profile.actions if k not in used]
    print()
    print("Nie ausgelöst: " + (", ".join(never) if never else "–"))


if __name__ == "__main__":
    main()

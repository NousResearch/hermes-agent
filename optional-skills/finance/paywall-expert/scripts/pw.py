#!/usr/bin/env python3
"""Paywall decisions: benchmarks, funnel diagnosis, test verdicts, money impact, decision log. Python 3.8+, no dependencies.

  pw.py bench    --metric view_paid --category photo --country JP --plan weekly --value 2.1
  pw.py funnel   --category photo --country US --plan weekly --views 10000 --trials 400 --paid 90
  pw.py compare  --a 1000,80,5.94 --b 1000,70,7.65      (users, buyers, net value per buyer)
  pw.py did      --before 800,90 --after 820,120 --ctrl-before 900,80 --ctrl-after 910,85
  pw.py size     --base 8 --lift 20 --daily 400
  pw.py price    --old 6.99 --new 8.99 --cr 8
  pw.py unit     --cr 8 --net 5.5 --cpi 0.40
  pw.py worth    --users 12000 --from 1.5 --to 2.2 --net 5.5
  pw.py log add  --app X --market JP --change "1500 -> 1800" --decision HOLD --result "p=0.13" --next "control country"
  pw.py log list --app X
Percentages are plain numbers: 8 means 8%.
"""
import argparse, datetime, json, math, os, sys
from statistics import NormalDist

N = NormalDist()
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references", "benchmarks.json")
CATS = ["All categories", "Education", "Entertainment", "Graphics & Design", "Health & Fitness",
        "Lifestyle", "Photo & Video", "Productivity", "Utilities"]
REGIONS = ["US", "Europe", "APAC", "LATAM", "MEA", "All"]
# The report names regions, not member countries. This grouping is ours.
MAP = {
    "US": "US",
    "Europe": "AT BE BG CH CY CZ DE DK EE ES FI FR GB UK GR HR HU IE IS IT LT LU LV MT NL NO PL PT RO RS SE SI SK UA",
    "APAC": "AU BD CN HK ID IN JP KH KR LK MM MO MY NP NZ PH SG TH TW VN",
    "LATAM": "AR BO BR CL CO CR DO EC GT HN MX NI PA PE PY SV UY VE",
    "MEA": "AE BH DZ EG GH IL IQ JO KE KW LB MA NG OM QA SA TN TZ UG ZA",
}


def die(msg):
    sys.exit("error: " + msg)


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def category(s):
    hits = [c for c in CATS if c.lower() == s.lower()] or [c for c in CATS if s.lower() in c.lower()]
    if len(hits) != 1:
        die(f"category '{s}' not covered or ambiguous. Use one of: {', '.join(CATS)}")
    return hits[0]


def region(a):
    if a.country:
        for x in REGIONS:
            if x.lower() == a.country.lower(): return x
        cc = a.country.upper()
        for r, l in MAP.items():
            if cc in l.split():
                if r != "US":
                    print(f"note: no {cc} benchmark exists; using {r}. A single country can sit far from its region.")
                return r
        die(f"{cc} has no clear region in the report (e.g. CA, TR, RU). Pass --region yourself and say so.")
    r = [x for x in REGIONS if x.lower() == (a.region or "All").lower()]
    return r[0] if r else die(f"region must be one of {', '.join(REGIONS)}")


def cell(metric, plan, cat, reg):
    d = json.load(open(DATA, encoding="utf-8"))[metric]
    if plan not in d:
        die(f"{metric} has no '{plan}' table; available: {', '.join(d)}")
    return d[plan][cat][reg]


def place(v, c):
    p25, med, p75, p90 = c
    if v >= p90: return "top 10%"
    if v >= p75: return "top 25% (p75-p90)"
    if v >= med: return "above median (median-p75)"
    if v >= p25: return "below median (p25-median)"
    return "bottom 25%"


def bench(a):
    cat, reg = category(a.category), region(a)
    if a.metric == "price" and a.plan == "all": die("price needs --plan weekly, monthly, annual or lifetime")
    if a.fx and a.metric != "price": die("--fx only applies to price")
    if a.value is not None and a.fx: a.value /= a.fx
    c = cell(a.metric, a.plan, cat, reg)
    f = (lambda x: f"${x:.2f}") if a.metric == "price" else (lambda x: f"{x:g}%")
    print(f"{a.metric} | {a.plan} | {cat} | {reg} (this benchmark is for {'all regions together' if reg == 'All' else reg + ' only'})")
    if c is None:
        print("no benchmark: fewer than 20 apps in this cell")
        c = cell(a.metric, a.plan, cat, "All")
        if c is None: return
        print("fallback, all regions:")
    print("p25 {} | median {} | p75 {} | p90 {}".format(*map(f, c)))
    if a.value is not None:
        rel = f", {a.value / c[1]:.2f}x the median" if c[1] else ""
        if a.metric == "price" and not a.fx:
            if a.value > 5 * c[3]: die(f"{a.value:g} does not look like USD. Benchmarks are USD: add --fx <local units per 1 USD>")
            print("note: value read as USD; for another currency add --fx")
        print(f"yours {f(a.value)}: {place(a.value, c)}{rel}")


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    m, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (m - h) / d, (m + h) / d


def check(n, k):
    if n <= 0 or k < 0 or k > n: die("need users > 0 and 0 <= buyers <= users")


def funnel(a):
    cat, reg = category(a.category), region(a)
    steps = [("view_paid", a.paid, a.views)]
    if a.trials:
        steps = [("view_trial", a.trials, a.views)] + steps
        if a.trial_paid is not None: steps.insert(1, ("trial_paid", a.trial_paid, a.trials))
    if a.trial_paid is not None and (not a.trials or a.trial_paid > a.paid): die("--trial-paid needs --trials and cannot exceed --paid")
    print(f"{cat} | {reg} | {a.plan}")
    print("views must be people who saw a paywall, not installs; paid means within 30 days")
    low = {}
    for m, k, n in steps:
        check(n, k)
        c, (lo, hi) = cell(m, a.plan, cat, reg), wilson(k, n)
        s = f"{m:<11} {pct(k/n)} (95% range {pct(lo)}-{pct(hi)})"
        if c is None: print(s + "  no benchmark"); continue
        print(f"{s}  median {c[1]:g}%, middle half {c[0]:g}-{c[2]:g}%  -> {place(100*k/n, c)}")
        if 100 * lo <= c[1] <= 100 * hi: print("            median is inside your range: not a real difference yet")
        if c[1] and 100 * hi < c[1]: low[m] = (100 * k / n) / c[1]
    print("users needed to detect a +20% relative change (split: per group | whole country with a control: per cell):")
    for m, k, n in steps:
        p = k / n
        if 0 < p and 1.2 * p < 1:
            s = per_group(p, 1.2 * p); print(f"  {m} {pct(p)} -> {pct(1.2 * p)}: {s:,} | {2 * s:,} {'trials' if m == 'trial_paid' else 'viewers'}")
    early = {m: r for m, r in low.items() if m != "view_paid"}
    if early:
        w = min(early, key=lambda m: early[m])
        print(f"weakest step: {w} ({early[w]:.2f}x the median)")
    elif low and a.trials and a.trial_paid is not None:
        print(f"weakest step: overall view_paid ({low['view_paid']:.2f}x) while no trial step is clearly low, so look at direct purchases ({pct((a.paid - a.trial_paid) / a.views)} of viewers)")
    elif low: print(f"overall view_paid is low ({low['view_paid']:.2f}x); add --trials and --trial-paid to locate the step")
    else: print("no step is clearly below the median")


def trip(s, n):
    try: v = [float(x) for x in s.split(",")]
    except ValueError: v = []
    if len(v) != n: die(f"expected {n} comma-separated numbers, got '{s}'")
    return v


def compare(a):
    (n1, k1, v1), (n2, k2, v2) = trip(a.a, 3), trip(a.b, 3)
    check(n1, k1); check(n2, k2)
    p1, p2 = k1 / n1, k2 / n2
    pool = (k1 + k2) / (n1 + n2)
    se0 = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    pc = 2 * (1 - N.cdf(abs(p2 - p1) / se0)) if se0 else 1
    r1, r2 = p1 * v1, p2 * v2
    se = math.sqrt(v1**2 * p1 * (1 - p1) / n1 + v2**2 * p2 * (1 - p2) / n2)
    d = r2 - r1
    lo, hi = d - 1.96 * se, d + 1.96 * se
    rel = lambda y, x: f"{100 * (y / x - 1):+.1f}%" if x else "n/a"
    print(f"conversion      A {pct(p1)}  B {pct(p2)}  {rel(p2, p1)}  p={pc:.3f}")
    print(f"revenue/user    A {r1:.4f}  B {r2:.4f}  {rel(r2, r1)}")
    print(f"B-A per user    {d:+.4f}  95% range {lo:+.4f} to {hi:+.4f}")
    if se: print(f"chance B earns more: {pct(N.cdf(d / se), 0)}")
    small = min(k1, k2, n1 - k1, n2 - k2) < 25
    if small: verdict = "HOLD, TOO SMALL: under 25 buyers (or non-buyers) in one group; no decision possible"
    elif a.before_after and not lo <= 0 <= hi:
        verdict = f"HOLD, NOT A RANDOM SPLIT: B earned {'more' if d > 0 else 'less'}, but the groups are not comparable; use 'did' with a control country"
    elif lo > 0: verdict = "SHIP B: it earns more"
    elif hi < 0: verdict = "ROLL BACK to A: B earns less"
    else: verdict = "HOLD, NO CLEAR WINNER: the range includes zero"
    print("verdict:", verdict)
    if (lo <= 0 <= hi or small) and not a.before_after:
        if d and se:
            m = ((1.96 + 0.84) * se / d) ** 2
            if m > 1: print(f"needed: about {math.ceil(n1 * m):,} users in A and {math.ceil(n2 * m):,} in B for an 80% chance to settle revenue/user, if today's gap is real")
        print("if the old group cannot grow, check 'size --fixed <its users>'")
    print("assumes a fixed value per buyer, random assignment and one look at the end")
    if a.before_after:
        print("WARNING before/after: traffic, creative, season or country mix may explain this. Use 'did' with a control country.")


def did(a):
    g = [trip(x, 2) for x in (a.before, a.after, a.ctrl_before, a.ctrl_after)]
    for n, k in g:
        check(n, k)
        if k == 0 or k == n: die("each group needs buyers and non-buyers")
    p = [k / n for n, k in g]
    lr = math.log(p[1] / p[0]) - math.log(p[3] / p[2])
    se = math.sqrt(sum((1 - q) / k for q, (n, k) in zip(p, g)))
    e = lambda x: f"{100 * (math.exp(x) - 1):+.1f}%"
    if (a.old is None) != (a.new is None) or (a.old is not None and min(a.old, a.new) <= 0): die("give both --old and --new, above 0")
    word = "conversion"
    if a.old:
        lr += math.log(a.new / a.old); word = "first-payment revenue per user"
    lo, hi = lr - 1.96 * se, lr + 1.96 * se
    print(f"changed market  {pct(p[0])} -> {pct(p[1])} ({e(math.log(p[1]/p[0]))})")
    print(f"control market  {pct(p[2])} -> {pct(p[3])} ({e(math.log(p[3]/p[2]))})")
    print(f"effect on {word}, control's move removed: {e(lr)}  95% range {e(lo)} to {e(hi)}  p={2 * (1 - N.cdf(abs(lr) / se)):.2f}")
    if min(k for _, k in g) < 25: print("verdict: HOLD, TOO SMALL: under 25 buyers in one group")
    else: print("verdict:", ("SHIP: " if a.old else "") + word + " went up" if lo > 0 else ("ROLL BACK: " if a.old else "") + word + " went down" if hi < 0 else "HOLD, NO CLEAR EFFECT")
    if not a.old: print("conversion only; for a price change add --old and --new")
    print("invalid if ads or creative changed in one market only.")


def size(a):
    p1 = a.base / 100; p2 = p1 * (1 + a.lift / 100)
    if not (0 < p1 < 1 and 0 < p2 < 1 and a.lift): die("base and base x lift must be between 0 and 100%, lift not 0")
    z = N.inv_cdf(0.975) + N.inv_cdf(a.power / 100)
    if (a.net_a is None) != (a.net_b is None): die("give both --net-a and --net-b")
    if a.net_a is not None:
        if a.fixed or a.control: die("--net-a/--net-b cannot be combined with --fixed or --control")
        r1, r2 = p1 * a.net_a, p2 * a.net_b
        if abs(r1 - r2) < 1e-9: die("both groups would earn the same per user; there is nothing to detect")
        n = math.ceil(z * z * (a.net_a**2 * p1 * (1 - p1) + a.net_b**2 * p2 * (1 - p2)) / (r1 - r2) ** 2)
        print(f"{n:,} users per group ({2*n:,} total) to detect revenue/user {r1:.4f} -> {r2:.4f} ({100*(r2/r1-1):+.1f}%) at {a.power:g}% power")
        if a.daily: print(f"about {math.ceil(2 * n / a.daily)} days at {a.daily:g} users/day; run whole weeks")
        return
    n = math.ceil(z * z * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2)
    if a.fixed and a.control: die("use --fixed or --control, not both")
    if a.fixed:
        room = ((p1 - p2) / z) ** 2 - p1 * (1 - p1) / a.fixed
        if room <= 0:
            print(f"IMPOSSIBLE: with the old group stuck at {a.fixed:g} users, no amount of new data can detect {pct(p1)} -> {pct(p2)}")
            print("collect more data at the old setting, or accept only detecting a bigger change")
            return
        n = math.ceil(p2 * (1 - p2) / room)
        print(f"{n:,} users needed in the new group (old group fixed at {a.fixed:g})")
        if a.daily: print(f"about {math.ceil(n / a.daily)} days at {a.daily:g} users/day")
        return
    if a.control:
        print(f"{2*n:,} users in each of the 4 cells (changed and control market, before and after) to detect {pct(p1)} -> {pct(p2)}")
        if a.daily: print(f"about {math.ceil(2 * n / a.daily)} days before and again after, at {a.daily:g} users/day per market")
        print("rough: assumes both markets have similar conversion")
        return
    print(f"{n:,} users per group ({2*n:,} total) to detect {pct(p1)} -> {pct(p2)} at {a.power:g}% power")
    if a.daily: print(f"about {math.ceil(2 * n / a.daily)} days at {a.daily:g} users/day; run whole weeks")


def price(a):
    if a.old <= 0 or a.new <= 0: die("prices must be positive")
    be = a.old / a.new
    print(f"price {100*(a.new/a.old-1):+.1f}% -> first-payment revenue is equal at {be:.3f}x the old conversion ({100*(be-1):+.1f}%)")
    if a.cr:
        if not 0 < a.cr < 100 or not 0 < a.keep <= 100: die("--cr and --keep must be between 0 and 100")
        n1, n2, p1 = a.old * a.keep / 100, a.new * a.keep / 100, a.cr / 100
        print(f"old conversion {a.cr:g}% -> break-even at {a.cr*be:.2f}%")
        print(f"net per buyer {n1:.2f} -> {n2:.2f} (keeping {a.keep:g}% after store fee; tax and refunds not removed)")
        print(f"if conversion moves by | becomes | net change per {a.users:g} users | users per group for a random split | per cell for a whole-country change with a control")
        z = N.inv_cdf(0.975) + N.inv_cdf(0.8)
        for ch in (0, -5, -10, -15, -20, -25, -30):
            p2 = p1 * (1 + ch / 100); d = p2 * n2 - p1 * n1
            n = math.ceil(z * z * (n1**2 * p1 * (1 - p1) + n2**2 * p2 * (1 - p2)) / d**2) if abs(d) > 1e-9 else 0
            print(f"  {ch:+d}% | {100*p2:.2f}% | {a.users * d:+,.0f} | " + (f"{n:,} | {2*n:,}" if n else "break-even, nothing to detect | same"))
        print("these rows are what-ifs. Nobody knows in advance which one happens, and there is no 'typical' drop to quote.")
    print("first payment only; renewals and refunds can move the answer")


def unit(a):
    v = a.cr / 100 * a.net
    print(f"net revenue per install {v:.3f} = highest break-even CPI")
    if a.cpi: print(f"at CPI {a.cpi:g}: ROAS {v / a.cpi:.2f}, profit per install {v - a.cpi:+.3f}, break-even conversion {100 * a.cpi / a.net:.2f}%")
    print("use one currency; net = after store fee, tax and refunds")


def worth(a):
    d = a.users * (a.to - a.frm) / 100 * a.net
    print(f"{a.users:g} users/month, {a.frm:g}% -> {a.to:g}%: {d:+,.0f} net per month, {12 * d:+,.0f} per year")
    print("first payment only, same traffic. This is the size of the prize, not a forecast.")


# Hermes port: state follows the active profile instead of ~/.paywall-expert.
HOME = os.path.join(os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes"), "paywall-expert")
LOG = os.environ.get("PAYWALL_LOG") or os.path.join(HOME, "decisions.jsonl")


def log(a):
    if a.action == "add":
        if not (a.app and a.change and a.decision): die("log add needs --app, --change and --decision")
        row = {"date": datetime.date.today().isoformat(), **{k: getattr(a, k) for k in ("app", "market", "change", "decision", "result", "next")}}
        os.makedirs(os.path.dirname(os.path.abspath(LOG)), exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("saved to", LOG); return
    rows = [json.loads(l) for l in open(LOG, encoding="utf-8") if l.strip()] if os.path.exists(LOG) else []
    rows = [r for r in rows if (not a.app or a.app.lower() in r["app"].lower()) and (not a.market or a.market.lower() == (r["market"] or "").lower())]
    if not rows: print("no decisions logged yet")
    for r in rows: print(" | ".join(str(r[k] or "-") for k in ("date", "app", "market", "decision", "change", "result", "next")))


def owner_rules():
    rules, f = [], os.path.join(HOME, "rules.md")
    if os.path.exists(f):
        with open(f, encoding="utf-8") as h: rules = [l.strip() for l in h if l.startswith("- ")]
    if rules: print("\nOWNER'S STANDING DECISIONS (override general advice; the answer must follow them):\n" + "\n".join(rules))


def per_group(p1, p2):
    z = N.inv_cdf(0.975) + N.inv_cdf(0.8)
    return math.ceil(z * z * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2)


def main():
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S = P.add_subparsers(dest="cmd", required=True)
    def seg(p):
        p.add_argument("--category", default="All categories"); p.add_argument("--region"); p.add_argument("--country")
        p.add_argument("--plan", default="all", choices=["all", "weekly", "monthly", "annual", "lifetime"])
    p = S.add_parser("bench"); seg(p); p.set_defaults(f=bench)
    p.add_argument("--metric", required=True, choices=["view_paid", "view_trial", "trial_paid", "price"]); p.add_argument("--value", type=float)
    p.add_argument("--fx", type=float, help="local currency units per 1 USD, for --metric price")
    p = S.add_parser("funnel"); seg(p); p.set_defaults(f=funnel)
    p.add_argument("--views", type=float, required=True); p.add_argument("--paid", type=float, required=True, help="all buyers, trial or direct")
    p.add_argument("--trials", type=float); p.add_argument("--trial-paid", type=float, help="buyers who came through a trial")
    p = S.add_parser("compare"); p.set_defaults(f=compare)
    p.add_argument("--a", required=True, help="users,buyers,net value per buyer"); p.add_argument("--b", required=True, help="same for B"); p.add_argument("--before-after", action="store_true")
    p = S.add_parser("did"); p.set_defaults(f=did)
    for x in ("--before", "--after", "--ctrl-before", "--ctrl-after"): p.add_argument(x, required=True, help="users,buyers")
    p.add_argument("--old", type=float, help="old price"); p.add_argument("--new", type=float, help="new price")
    p = S.add_parser("size"); p.set_defaults(f=size)
    p.add_argument("--base", type=float, required=True); p.add_argument("--lift", type=float, required=True)
    p.add_argument("--daily", type=float); p.add_argument("--fixed", type=float, help="old group size that cannot grow")
    p.add_argument("--net-a", type=float, help="net value per buyer now (tests where price or plan changes)"); p.add_argument("--net-b", type=float, help="net value per buyer in the new version")
    p.add_argument("--control", action="store_true", help="whole-country change read with did"); p.add_argument("--power", type=float, default=80)
    p = S.add_parser("price"); p.set_defaults(f=price)
    p.add_argument("--old", type=float, required=True); p.add_argument("--new", type=float, required=True); p.add_argument("--cr", type=float, help="conversion now, percent")
    p.add_argument("--keep", type=float, default=85, help="percent kept after store fee (default 85)"); p.add_argument("--users", type=float, default=10000, help="users per month")
    p = S.add_parser("unit"); p.set_defaults(f=unit)
    p.add_argument("--cr", type=float, required=True); p.add_argument("--net", type=float, required=True); p.add_argument("--cpi", type=float)
    p = S.add_parser("worth", help="money value of a conversion gap"); p.set_defaults(f=worth)
    p.add_argument("--users", type=float, required=True, help="per month"); p.add_argument("--from", dest="frm", type=float, required=True)
    p.add_argument("--to", type=float, required=True); p.add_argument("--net", type=float, required=True, help="net value per buyer")
    p = S.add_parser("log", help="decision history"); p.set_defaults(f=log)
    p.add_argument("action", choices=["add", "list"]); p.add_argument("--decision", choices=["SHIP", "HOLD", "ROLL BACK", "FIX FIRST"])
    for x in ("app", "market", "change", "result", "next"): p.add_argument("--" + x)
    a = P.parse_args(); a.f(a)
    if a.cmd in ("bench", "funnel"): print("benchmark source, cite exactly: Adapty, State of Paywalls 2026 (App Store, Oct 2025-Sep 2026)")
    owner_rules()


if __name__ == "__main__":
    main()

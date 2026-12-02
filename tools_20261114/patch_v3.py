"""Patch v3 copies of attack.py / overwrite.py: record vote histograms + exact p-values, and
optionally require that every row's bits/images equal a previous run (--expect)."""
import sys
from pathlib import Path

D = Path(sys.argv[1])


def patch(name, pairs):
    p = D / name
    text = p.read_text(encoding='utf-8')
    for old, new in pairs:
        n = text.count(old)
        if n != 1:
            raise SystemExit('%s: expected 1 match, got %d for %r' % (name, n, old[:80]))
        text = text.replace(old, new)
    p.write_text(text, encoding='utf-8')


EXPECT_ARG = ("    p.add_argument('--out', required=True)\n",
              "    p.add_argument('--out', required=True)\n"
              "    p.add_argument('--expect', help='previous results.jsonl; every row must reproduce its bits/images')\n")
EXPECT_LOAD = ("    sys.path.insert(0, str(pipeline_dir))\n",
               "    sys.path.insert(0, str(pipeline_dir))\n"
               "    from pvalue import exact_pvalue\n"
               "    expected = None\n"
               "    if args.expect:\n"
               "        expected = {}\n"
               "        for line in open(args.expect):\n"
               "            e = json.loads(line)\n"
               "            expected[(e['attack'], e['strength'])] = e\n")
EXPECT_CHECK = (
    "        if expected is not None:\n"
    "            old = expected[(entry['attack'], entry['strength'])]\n"
    "            require(old['ordinary_correct'] == entry['ordinary_correct'], 'Rerun differs: ordinary %s %s' % (entry['attack'], entry['strength']))\n"
    "            for a, b in zip(old['identities'], entry['identities']):\n"
    "                require((a['split'], a['identity'], a['bits'], a['images']) == (b['split'], b['identity'], b['bits'], b['images']),\n"
    "                        'Rerun differs: %s %s %s' % (entry['attack'], entry['strength'], a['identity']))\n")
HIST = ("position_correct=[sum(v == word[{v}] for v in g) for {v}, g in enumerate(votes)] if word else None))",
        "position_correct=[sum(v == word[{v}] for v in g) for {v}, g in enumerate(votes)] if word else None,\n"
        "                            hist=[[g.count(s) for s in range(10)] for g in votes],\n"
        "                            p_value=exact_pvalue([[g.count(s) for s in range(10)] for g in votes], word)[0] if word else None))")
BRIEF_OLD = "'%s:%d/16%s' % (e['identity'], e['bits'], '' if e['accepted'] == e['identity'] else '(X)')"
BRIEF_NEW = "'%s:%d/16%s,p=%.1e' % (e['identity'], e['bits'], '' if e['accepted'] == e['identity'] else '(X)', e['p_value'])"

patch('attack.py', [
    EXPECT_ARG, EXPECT_LOAD,
    tuple(s.format(v='p') for s in HIST),
    (BRIEF_OLD, BRIEF_NEW),
    ("        entry = dict(attack=attack, strength=strength, **(extra or {}), **result)\n",
     "        entry = dict(attack=attack, strength=strength, **(extra or {}), **result)\n" + EXPECT_CHECK),
])

patch('overwrite.py', [
    EXPECT_ARG, EXPECT_LOAD,
    tuple(s.format(v='q') for s in HIST),
    (BRIEF_OLD, BRIEF_NEW),
    ("                    accepted=d['accepted_identity'] == ATTACKER)\n",
     "                    accepted=d['accepted_identity'] == ATTACKER,\n"
     "                    p_value=exact_pvalue([[g.count(s) for s in range(10)] for g in votes], attacker_word)[0])\n"),
    ("        log.write(json.dumps(entry) + '\\n'); log.flush()\n",
     EXPECT_CHECK.replace('        ', '        ', 1) +
     "        if expected is not None and 'attacker' in entry:\n"
     "            a = expected[(entry['attack'], entry['strength'])]['attacker']\n"
     "            require((a['bits'], a['images']) == (entry['attacker']['bits'], entry['attacker']['images']), 'Rerun differs: attacker')\n"
     "        log.write(json.dumps(entry) + '\\n'); log.flush()\n"),
    ("' attacker:%d/16%s' % (entry['attacker']['bits'], '' if entry['attacker']['accepted'] else '(X)')",
     "' attacker:%d/16%s,p=%.1e' % (entry['attacker']['bits'], '' if entry['attacker']['accepted'] else '(X)', entry['attacker']['p_value'])"),
])
print('patched')

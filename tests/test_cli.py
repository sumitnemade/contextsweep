import json

from conftest import build_conversation
from contextsweep.cli import main


def _write_conv(tmp_path):
    system, messages = build_conversation()
    path = tmp_path / "conv.json"
    path.write_text(json.dumps({"system": system, "messages": messages}), encoding="utf-8")
    return str(path)


def test_run_outputs_managed_json(tmp_path, capsys):
    inp = _write_conv(tmp_path)
    db = str(tmp_path / "cs.db")
    rc = main(["run", inp, "--db", db, "--session", "cli-test",
               "--budget", "4500", "--reserve", "500"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["messages"]) == len(json.load(open(inp))["messages"])
    rep = out["report"]
    assert rep["tokens_after"] <= rep["budget_effective"]
    assert rep["evicted"] and rep["evicted"][0]["turn"] == 0
    assert "[contextsweep:archived" in out["messages"][0]["content"]


def test_stats_show_search_pin(tmp_path, capsys):
    inp = _write_conv(tmp_path)
    db = str(tmp_path / "cs.db")
    sess = "cli-test"
    main(["run", inp, "--db", db, "--session", sess, "--budget", "4500"])

    capsys.readouterr()
    rc = main(["stats", "--db", db, "--session", sess])
    assert rc == 0
    stats_out = capsys.readouterr().out
    assert "evicted=" in stats_out and "archived_tokens=" in stats_out

    # get an aid from a fresh run report
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        main(["run", inp, "--db", db, "--session", sess, "--budget", "4500"])
    aid = json.loads(buf.getvalue())["report"]["evicted"][0]["aid"]

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["show", aid, "--db", db, "--session", sess])
    assert rc == 0
    assert buf.getvalue().startswith("PROJECT SCAFFOLD EXAMPLE")

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["search", "scaffold boilerplate", "--db", db, "--session", sess])
    assert rc == 0
    assert aid in buf.getvalue()

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["pin", aid, "--db", db, "--session", sess])
    assert rc == 0
    assert "pinned" in buf.getvalue()


def test_run_to_out_file(tmp_path, capsys):
    inp = _write_conv(tmp_path)
    out_path = tmp_path / "managed.json"
    rc = main(["run", inp, "--db", str(tmp_path / "cs.db"), "--session", "s",
               "--budget", "4500", "--out", str(out_path)])
    assert rc == 0
    note = capsys.readouterr().out
    assert "wrote" in note
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert "messages" in data and "report" in data


def test_show_unknown_id_fails_cleanly(tmp_path, capsys):
    rc = main(["show", "cs_9999_nope", "--db", str(tmp_path / "cs.db")])
    assert rc == 1
    assert "unknown archive_id" in capsys.readouterr().out

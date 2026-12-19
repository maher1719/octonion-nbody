from octonion_nbody import load_scenario_json, save_scenario_json

def test_scenario_json_load_and_save_roundtrip(tmp_path):
    scenario_file = tmp_path / "rosette.json"
    scenario_file.write_text(
        """
        {
          "shift_to_barycenter": true,
          "simulation": {"years": 0.2, "dt": 0.001, "record_interval": 5},
          "vacuum": {
            "u": [0.5, 2.0, -0.3, 0.1, 2e-6, 0.0, -1e-6, 5e-7],
            "q": [0.0, 1.0, -0.4, 0.2, 0.0, 1e-6, 0.0, -1e-6],
            "calibrate_isotropy": true
          },
          "bodies": [
            {"kind": "body", "name": "Star", "mass": 1.0, "position": [0, 0, 0], "velocity": [0, 0, 0]},
            {"kind": "orbiter", "name": "Planet", "mass": 1e-5, "around": "Star", "radius": 1.0}
          ]
        }
        """,
        encoding="utf-8",
    )

    bodies, cfg = load_scenario_json(scenario_file)
    assert [b.name for b in bodies] == ["Star", "Planet"]
    assert cfg.years == 0.2
    assert cfg.vacuum is not None and not cfg.vacuum.u.is_quaternionic

    saved = save_scenario_json(tmp_path / "resolved.json", bodies, cfg)
    bodies2, cfg2 = load_scenario_json(saved)
    assert cfg2.vacuum == cfg.vacuum
    assert len(bodies2) == 2

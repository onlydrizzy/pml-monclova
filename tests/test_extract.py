from datetime import date

import pytest

from pml.extract import SWPMLClient, windows

XML = b"""<Reporte><nombre>PML</nombre><Resultados><Nodo><clv_nodo>06MON-115</clv_nodo><Valores>
<Valor><fecha>2024-01-01</fecha><hora>1</hora><pml>1.5</pml><pml_ene>1</pml_ene><pml_per>0.5</pml_per><pml_cng>0</pml_cng></Valor>
</Valores></Nodo></Resultados></Reporte>"""
JSON = (b'{"status":"OK","Resultados":[{"clv_nodo":"06MON-115","Valores":[{"fecha":"2024-01-01","hora":"1",'
        b'"pml":"1.5","pml_ene":"1","pml_per":"0.5","pml_cng":"0"}]}]}')


def test_url_and_api_limits():
    c = SWPMLClient()
    url = c.build_url("MDA", ["06MON-115", "06AEO-115"], date(2024, 1, 1), date(2024, 1, 7))
    assert url.endswith("/SIN/MDA/06MON-115,06AEO-115/2024/01/01/2024/01/07/JSON")
    with pytest.raises(ValueError):
        c.build_url("MDA", ["x"], date(2024, 1, 1), date(2024, 1, 8))      # > 7 días
    with pytest.raises(ValueError):
        c.build_url("MDA", ["x"] * 21, date(2024, 1, 1), date(2024, 1, 1))  # > 20 nodos


def test_windows_cover_range_exactly_once():
    w = list(windows(date(2024, 1, 1), date(2025, 6, 30), 7))
    assert w[0][0] == date(2024, 1, 1) and w[-1][1] == date(2025, 6, 30)
    assert all((b - a).days <= 6 for a, b in w)
    assert sum((b - a).days + 1 for a, b in w) == (date(2025, 6, 30) - date(2024, 1, 1)).days + 1


@pytest.mark.parametrize("payload", [XML, JSON])
def test_parse_json_and_xml(payload):
    assert SWPMLClient.parse(payload, "MDA") == [{"proceso": "MDA", "clv_nodo": "06MON-115", "fecha": "2024-01-01",
                                                  "hora": "1", "pml": "1.5", "pml_ene": "1", "pml_per": "0.5",
                                                  "pml_cng": "0"}]

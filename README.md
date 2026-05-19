# IDC Trade Analyse 

Dieses Projekt analysiert IDC-Handelsdaten mehrerer BHKW-Standorte. Im Fokus stehen die erzielten Handelsresultate gegen die Intraday-Benchmarks ID1 und ID3 sowie Faelle, in denen trotz `P_el = 0` ein Revenue ungleich 0 auftritt.

## Projektstruktur

```text
.
+-- data/
|   +-- IDC_Daten.csv
|   +-- IDC_Daten_zum_Validieren.xlsx
|   +-- archiv/
+-- plots/
|   +-- Task1_Performance_vs_ID1-Kauf&Verkauf.png
|   +-- Task1_Performance_vs_ID3-Kauf&Verkauf.png
|   +-- Task2_*.png
|   +-- additional_analysis/
+-- src/
|   +-- analysis.py
+-- Praesentation.pptx
```

## Daten

Die Hauptdaten liegen in `data/IDC_Daten.csv`.

- Zeitraum: 01.02.2024 bis 31.01.2025, viertelstuendlich
- Benchmarks: `ID1 (EUR/MWh)` und `ID3 (EUR/MWh)`
- Standorte: `Standort_00` bis `Standort_32`
- Je Standort:
  - `P_el (kW)`: elektrische Leistung
  - `Revenues (EUR)`: erzielter Erloes bzw. Kosten

Die Datei `data/IDC_Daten_zum_Validieren.xlsx` dient als Excel-basierte Validierung bzw. Gegenrechnung.

## Analyse

Die zentrale Logik liegt in `src/analysis.py` in der Klasse `IDCAnalysis`.

### Task 1: Performance gegen ID1/ID3

Berechnet werden je Standort:

- erzielter Preis: `Revenue / Energie`
- Spread gegen ID1 und ID3
- Overperformance und Underperformance getrennt nach Kauf und Verkauf
- Score je Standort:

```text
Score = OP-Anteil * durchschnittliche OP-Magnitude
      - UP-Anteil * durchschnittliche UP-Magnitude
```

Positive Scores bedeuten, dass die Outperformance gegen den jeweiligen Benchmark ueberwiegt.

### Task 2: Zero-Net-Volume-Trades

Untersucht werden Faelle mit:

```text
P_el = 0
Revenue != 0
```

Ausgegeben werden Anzahl, profitable/unprofitable Faelle, Gesamterloes, Durchschnittserloes, zeitliche Verteilung und Gleichzeitigkeit ueber mehrere Standorte.

## Ausfuehrung

Voraussetzungen:

```bash
pip install pandas numpy matplotlib
```

Analyse starten:

```bash
python src/analysis.py
```

Das Skript gibt die wichtigsten Kennzahlen in der Konsole aus und oeffnet die erzeugten Matplotlib-Grafiken.

## Ergebnisse

Bereits exportierte Grafiken liegen im Ordner `plots/`.

Die PowerPoint-Datei `Praesentation.pptx` fasst Aufgabenstellung, Methodik, Ergebnisse, Fazit und Limitationen zusammen.

## Hinweise

- Die Excel-Validierung zeigt kleinere Abweichungen zur Python-Auswertung. Vermutete Ursache ist im Datentransfer bzw. in der Excel-Auswertung.

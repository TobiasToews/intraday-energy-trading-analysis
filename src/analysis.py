"""Analyse der IDC-Marktdaten eines Heizkraftwerks.

Dieses Modul analysiert IDC (Intraday Continuous) Handelsmarktdaten,
einschließlich Performance-Metriken gegen Benchmark-Indizes (ID1, ID3)
und Identifikation von Zero-Volume-Trades.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Helper functions (module-level, stateless)
# ============================================================

def rename_column(col: str) -> str:
    """Spaltenheader in standardisiertes Format umbenennen."""
    if " - " not in col:
        return col
    standort, typ = col.split(" - ", maxsplit=1)
    typ_map = {"P_el (kW)": "power", "Revenues (€)": "revenue"}
    return f"{standort}_{typ_map[typ]}" if typ in typ_map else col


# ============================================================
# Main analysis class
# ============================================================

class IDCAnalysis:
    """
    Analyse der IDC-Vermarktung von BHKWs.

    Aufgabe 1: Vergleich der erzielten Preise mit ID1/ID3 (Gesamt, Kauf, Verkauf)
    Aufgabe 2: Analyse von Zero-Net-Volume-Trades (Einnahmen/Ausgaben bei 0 MWh Netto-Volumen)
    """

    def __init__(self, filepath: str):
        self.df             = self._load_and_transform(filepath)
        self.interval_hours = self._detect_interval()
        self._prepare_trading_data()
        self._compute_spreads()
        self._compute_zero_net_vol_trades()
        self._compute_performance_masks()

    # ----------------------------------------------------------
    # Initialisierung
    # ----------------------------------------------------------

    def _load_and_transform(self, filepath: str) -> pd.DataFrame:
        """Lädt die CSV-Datei, bereinigt Spaltennamen, konvertiert Einheiten und setzt den Zeitindex."""
        df = pd.read_csv(filepath)
        df.rename(columns={
            "TimestampUtc": "Timestamp",
            "ID1 (€/MWh)":  "ID1",
            "ID3 (€/MWh)":  "ID3",
        }, inplace=True)
        df.columns = [rename_column(col) for col in df.columns]

        power_cols = df.columns[df.columns.str.contains("_power")]
        df.loc[:, power_cols] *= 0.001                                        # kW → MW
        df.loc[:, power_cols] = df.loc[:, power_cols].where(
            df.loc[:, power_cols].abs() >= 1e-3, 0                            # Messrauschen → 0
        )
        df.set_index("Timestamp", inplace=True)
        df.index = pd.to_datetime(df.index, utc=True, errors="raise")
        return df

    def _detect_interval(self) -> float:
        """Erkennt das Zeitintervall der Daten in Stunden."""
        return self.df.index.to_series().diff().mode()[0].total_seconds() / 3600

    def _prepare_trading_data(self):
        """Berechnet Power, Revenue, Masken und Preise."""
        self.power   = self.df.filter(like="_power")
        self.revenue = self.df.filter(like="_revenue")
        self.power.columns   = self.power.columns.str.replace("_power",   "", regex=False)
        self.revenue.columns = self.revenue.columns.str.replace("_revenue", "", regex=False)

        self.sell_mask  = self.power > 0
        self.buy_mask   = self.power < 0
        self.trade_mask = self.power != 0

        self.power       = self.power * self.interval_hours        # MW → MWh
        self.prices      = self.revenue.div(self.power.where(self.trade_mask))
        self.prices_sell = self.prices.where(self.sell_mask)
        self.prices_buy  = self.prices.where(self.buy_mask)

        self.vol_all  = self.power.abs().where(self.trade_mask)
        self.vol_buy  = self.power.abs().where(self.buy_mask)
        self.vol_sell = self.power.abs().where(self.sell_mask)

    def _compute_spreads(self):
        """Berechnet alle Spreads gegenüber ID1 und ID3."""
        self.delta_id1      = self.prices.subtract(self.df["ID1"], axis=0)
        self.delta_id3      = self.prices.subtract(self.df["ID3"], axis=0)
        self.delta_id1_buy  = self.prices_buy.subtract(self.df["ID1"],  axis=0)
        self.delta_id3_buy  = self.prices_buy.subtract(self.df["ID3"],  axis=0)
        self.delta_id1_sell = self.prices_sell.subtract(self.df["ID1"], axis=0)
        self.delta_id3_sell = self.prices_sell.subtract(self.df["ID3"], axis=0)

        # Gesamtperformance: Verkauf delta > 0 = gut, Kauf delta < 0 = gut → vereinheitlicht
        self.performance_id1 = self.delta_id1.where(self.sell_mask, -self.delta_id1.where(self.buy_mask))
        self.performance_id3 = self.delta_id3.where(self.sell_mask, -self.delta_id3.where(self.buy_mask))

    def _compute_zero_net_vol_trades(self):
        """Identifiziert Zero-Net-Volume-Trades (power=0, revenue≠0)."""
        self.znv_mask       = (self.power == 0) & (self.revenue != 0)
        self.znv_revenue    = self.revenue.where(self.znv_mask).dropna(how="all")
        self.znv_timestamps = self.znv_mask.any(axis=1)

    def _compute_performance_masks(self):
        """Berechnet Over-/Underperformance-Masken für Kauf/Verkauf vs. ID1 und ID3."""
        rev_pos = self.revenue > 0
        rev_neg = self.revenue < 0
        id1, id3 = self.df["ID1"], self.df["ID3"]

        def _op_buy(bm):
            return (self.prices_buy.lt(bm, axis=0).where(rev_neg & self.buy_mask,  False)
                  | self.prices_buy.gt(bm, axis=0).where(rev_pos & self.buy_mask,  False))

        def _up_buy(bm):
            return (self.prices_buy.gt(bm, axis=0).where(rev_neg & self.buy_mask,  False)
                  | self.prices_buy.lt(bm, axis=0).where(rev_pos & self.buy_mask,  False))

        def _op_sell(bm):
            return (self.prices_sell.gt(bm, axis=0).where(rev_pos & self.sell_mask, False)
                  | self.prices_sell.lt(bm, axis=0).where(rev_neg & self.sell_mask, False))

        def _up_sell(bm):
            return (self.prices_sell.lt(bm, axis=0).where(rev_pos & self.sell_mask, False)
                  | self.prices_sell.gt(bm, axis=0).where(rev_neg & self.sell_mask, False))

        self.op_buy1,  self.up_buy1  = _op_buy(id1),  _up_buy(id1)
        self.op_buy3,  self.up_buy3  = _op_buy(id3),  _up_buy(id3)
        self.op_sell1, self.up_sell1 = _op_sell(id1), _up_sell(id1)
        self.op_sell3, self.up_sell3 = _op_sell(id3), _up_sell(id3)

    # ----------------------------------------------------------
    # Aufgabe 1: Performance-Analyse
    # ----------------------------------------------------------

    def performance_count_summary(self) -> pd.DataFrame:
        """Anteil der Over-/Underperformance gegenüber ID1/ID3 bei Kauf/Verkauf."""
        n_buy, n_sell = self.buy_mask.sum(), self.sell_mask.sum()
        return pd.DataFrame({
            "Buy OP ID1 (%)":  (self.op_buy1.sum()  / n_buy  * 100).round(1),
            "Buy UP ID1 (%)":  (self.up_buy1.sum()  / n_buy  * 100).round(1),
            "Buy OP ID3 (%)":  (self.op_buy3.sum()  / n_buy  * 100).round(1),
            "Buy UP ID3 (%)":  (self.up_buy3.sum()  / n_buy  * 100).round(1),
            "Sell OP ID1 (%)": (self.op_sell1.sum() / n_sell * 100).round(1),
            "Sell UP ID1 (%)": (self.up_sell1.sum() / n_sell * 100).round(1),
            "Sell OP ID3 (%)": (self.op_sell3.sum() / n_sell * 100).round(1),
            "Sell UP ID3 (%)": (self.up_sell3.sum() / n_sell * 100).round(1),
        })

    def performance_magnitude_summary(self) -> pd.DataFrame:
        """Ø Spread bei Over-/Underperformance gegenüber ID1/ID3 bei Kauf/Verkauf."""
        return pd.DataFrame({
            "Ø Spread Buy OP ID1":  self.delta_id1_buy.where(self.op_buy1).mean().round(3),
            "Ø Spread Buy UP ID1":  self.delta_id1_buy.where(self.up_buy1).mean().round(3),
            "Ø Spread Sell OP ID1": self.delta_id1_sell.where(self.op_sell1).mean().round(3),
            "Ø Spread Sell UP ID1": self.delta_id1_sell.where(self.up_sell1).mean().round(3),
            "Ø Spread Buy OP ID3":  self.delta_id3_buy.where(self.op_buy3).mean().round(3),
            "Ø Spread Buy UP ID3":  self.delta_id3_buy.where(self.up_buy3).mean().round(3),
            "Ø Spread Sell OP ID3": self.delta_id3_sell.where(self.op_sell3).mean().round(3),
            "Ø Spread Sell UP ID3": self.delta_id3_sell.where(self.up_sell3).mean().round(3),
        })

    def _performance_score(self, op_buy, up_buy, op_sell, up_sell,
                            delta_buy, delta_sell, suffix: str) -> pd.DataFrame:
        """Hilfsmethode: Score = Anteil × Ø |Spread| für Kauf und Verkauf."""
        def score(op, up, delta, total):
            op_share = op.sum() / total.sum()
            up_share = up.sum() / total.sum()
            return (op_share * delta.where(op).mean().abs()
                  - up_share * delta.where(up).mean().abs()).round(3)

        return pd.DataFrame({
            f"Score Buy {suffix}":  score(op_buy,  up_buy,  delta_buy,  self.buy_mask),
            f"Score Sell {suffix}": score(op_sell, up_sell, delta_sell, self.sell_mask),
        })

    def performance_score(self) -> pd.DataFrame:
        """Gewichteter Score vs. ID1: Anteil × Ø Magnitude (positiv = Outperformance überwiegt)."""
        return self._performance_score(
            self.op_buy1, self.up_buy1, self.op_sell1, self.up_sell1,
            self.delta_id1_buy, self.delta_id1_sell, "ID1"
        )

    def performance_score_id3(self) -> pd.DataFrame:
        """Gewichteter Score vs. ID3: Anteil × Ø Magnitude (positiv = Outperformance überwiegt)."""
        return self._performance_score(
            self.op_buy3, self.up_buy3, self.op_sell3, self.up_sell3,
            self.delta_id3_buy, self.delta_id3_sell, "ID3"
        )

    def sum_of_profits_and_losses(self) -> pd.DataFrame:
        """Summe der Spreads bei Over-/Underperformance je Standort gegenüber ID1/ID3."""
        return pd.DataFrame({
            "Profit Buy ID1":  self.delta_id1_buy.where(self.op_buy1).sum().round(2),
            "Loss Buy ID1":    self.delta_id1_buy.where(self.up_buy1).sum().round(2),
            "Profit Sell ID1": self.delta_id1_sell.where(self.op_sell1).sum().round(2),
            "Loss Sell ID1":   self.delta_id1_sell.where(self.up_sell1).sum().round(2),
            "Profit Buy ID3":  self.delta_id3_buy.where(self.op_buy3).sum().round(2),
            "Loss Buy ID3":    self.delta_id3_buy.where(self.up_buy3).sum().round(2),
            "Profit Sell ID3": self.delta_id3_sell.where(self.op_sell3).sum().round(2),
            "Loss Sell ID3":   self.delta_id3_sell.where(self.up_sell3).sum().round(2),
        })

    def trades_summary(self) -> pd.DataFrame:
        """Anzahl Käufe und Verkäufe pro Standort."""
        ratio = self.sell_mask.sum().div(self.buy_mask.sum()).replace([np.inf, -np.inf], np.nan)
        return pd.DataFrame({
            "Verkäufe":       self.sell_mask.sum(),
            "Käufe":          self.buy_mask.sum(),
            "Verhältnis V/K": ratio.round(2),
            "Differenz V-K":  self.sell_mask.sum() - self.buy_mask.sum(),
        })

    def _best_time(self, groupby_series: pd.Series) -> pd.DataFrame:
        """Hilfsmethode: Beste Handelszeit pro Standort für Kauf/Verkauf vs. ID1/ID3."""
        configs = {
            "Δ_ID1_kauf":    (self.delta_id1_buy,  "idxmin"),
            "Δ_ID3_kauf":    (self.delta_id3_buy,  "idxmin"),
            "Δ_ID1_verkauf": (self.delta_id1_sell, "idxmax"),
            "Δ_ID3_verkauf": (self.delta_id3_sell, "idxmax"),
        }
        result = {
            name: getattr(delta.groupby(groupby_series).mean(), fn)()
            for name, (delta, fn) in configs.items()
        }
        df_out = pd.DataFrame(result)
        df_out.index.name = "Standort"
        return df_out

    def best_hours(self) -> pd.DataFrame:
        """Beste Handelsstunde pro Standort (Kauf: min Spread, Verkauf: max Spread)."""
        return self._best_time(pd.Series(self.df.index.hour, index=self.df.index))

    def best_weekdays(self) -> pd.DataFrame:
        """Beste Handelstage pro Standort (Kauf: min Spread, Verkauf: max Spread)."""
        return self._best_time(pd.Series(self.df.index.dayofweek, index=self.df.index))

    def best_months(self) -> pd.DataFrame:
        """Beste Handelsmonate pro Standort (Kauf: min Spread, Verkauf: max Spread)."""
        return self._best_time(pd.Series(self.df.index.month, index=self.df.index))

    def _plot_performance_overview(self, suffix: str, score_df: pd.DataFrame):
        """Hilfsmethode: Performance-Übersicht für einen Benchmark."""
        counts = self.performance_count_summary()
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle(f"Performance vs. {suffix} — Kauf & Verkauf", fontsize=13)
        counts[[f"Buy OP {suffix} (%)",  f"Buy UP {suffix} (%)"]].plot(
            kind="bar", ax=axes[0], title="Kauf: Anteil OP vs UP"
        )
        counts[[f"Sell OP {suffix} (%)", f"Sell UP {suffix} (%)"]].plot(
            kind="bar", ax=axes[1], title="Verkauf: Anteil OP vs UP"
        )
        score_df.plot(kind="bar", ax=axes[2], title="Gesamt-Score (positiv = gut)")
        axes[2].axhline(0, color="red", linestyle="--")
        plt.tight_layout()

    def plot_performance_overview(self):
        """Visualisiert Performance-Metriken für Kauf/Verkauf vs. ID1-Benchmark."""
        self._plot_performance_overview("ID1", self.performance_score())

    def plot_performance_overview_id3(self):
        """Visualisiert Performance-Metriken für Kauf/Verkauf vs. ID3-Benchmark."""
        self._plot_performance_overview("ID3", self.performance_score_id3())

    def _plot_best_time_pies(self, data: pd.DataFrame, labels_map: dict,
                             label_fn, suptitle: str):
        """Hilfsmethode: 2×2 Pie-Charts für beste Handelszeit je Standort."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        fig.suptitle(suptitle, fontsize=13)
        for ax, (col, title) in zip(axes.flatten(), labels_map.items()):
            counts = data[col].value_counts().sort_index()
            ax.pie(counts, labels=[label_fn(k) for k in counts.index],
                   autopct="%1.1f%%", startangle=90)
            ax.set_title(title)
        plt.tight_layout()

    def plot_best_hours(self):
        """Pie-Charts: Verteilung der besten Handelsstunden über alle Standorte."""
        self._plot_best_time_pies(
            self.best_hours(),
            {"Δ_ID1_kauf": "Beste Kaufstunde vs. ID1",
             "Δ_ID3_kauf": "Beste Kaufstunde vs. ID3",
             "Δ_ID1_verkauf": "Beste Verkaufstunde vs. ID1",
             "Δ_ID3_verkauf": "Beste Verkaufstunde vs. ID3"},
            label_fn=lambda h: f"{h}:00 Uhr",
            suptitle="Beste Handelsstunden je Standort",
        )

    def plot_best_weekdays(self):
        """Pie-Charts: Verteilung der besten Handelstage über alle Standorte."""
        day_labels = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]
        self._plot_best_time_pies(
            self.best_weekdays(),
            {"Δ_ID1_kauf": "Beste Kauftage vs. ID1",
             "Δ_ID3_kauf": "Beste Kauftage vs. ID3",
             "Δ_ID1_verkauf": "Beste Verkaufstage vs. ID1",
             "Δ_ID3_verkauf": "Beste Verkaufstage vs. ID3"},
            label_fn=lambda d: day_labels[d],
            suptitle="Beste Handelstage je Standort",
        )

    def plot_best_months(self):
        """Pie-Charts: Verteilung der besten Handelsmonate über alle Standorte."""
        month_labels = ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun",
                        "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]
        self._plot_best_time_pies(
            self.best_months(),
            {"Δ_ID1_kauf": "Beste Kaufmonate vs. ID1",
             "Δ_ID3_kauf": "Beste Kaufmonate vs. ID3",
             "Δ_ID1_verkauf": "Beste Verkaufsmonate vs. ID1",
             "Δ_ID3_verkauf": "Beste Verkaufsmonate vs. ID3"},
            label_fn=lambda m: month_labels[m - 1],
            suptitle="Beste Handelsmonate je Standort",
        )

    # ----------------------------------------------------------
    # Aufgabe 2: Zero-Net-Volume-Analyse
    # ----------------------------------------------------------

    def zero_net_vol_summary(self) -> pd.DataFrame:
        """Zusammenfassung der Zero-Net-Volume-Trades pro Standort."""
        rev = self.znv_revenue
        return pd.DataFrame({
            "Anzahl":           rev.count(),
            "Davon profitabel": (rev > 0).sum(),
            "Davon Verlust":    (rev < 0).sum(),
            "Erlös gesamt (€)": rev.sum().round(2),
            "Erlös Ø (€)":      rev.mean().round(2),
        })

    def zero_net_vol_market_conditions(self) -> dict:
        """ID1-Preis und Volatilität zum Zeitpunkt der Zero-Net-Volume-Trades."""
        id1_vol = self.df["ID1"].rolling(window=4).std()
        return {
            "id1_mean_at_znv":  self.df["ID1"].where(self.znv_timestamps).mean(),
            "id1_mean_overall": self.df["ID1"].mean(),
            "vol_mean_at_znv":  id1_vol.where(self.znv_timestamps).mean(),
            "vol_mean_overall": id1_vol.mean(),
        }

    def zero_net_vol_simultaneity(self) -> pd.Series:
        """Wie viele Standorte haben gleichzeitig einen Zero-Net-Volume-Trade."""
        s = self.znv_mask.sum(axis=1)
        return s[s > 0].value_counts().sort_index()

    def plot_zero_net_vol_time_distribution(self):
        """Balkendiagramme: zeitliche Verteilung der Zero-Net-Volume-Trades."""
        idx = self.df.index[self.znv_timestamps]
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        fig.suptitle("Zeitliche Verteilung der Zero-Net-Volume-Trades", fontsize=13)
        configs = [
            (idx.hour,      axes[0], "Stunde (0–23)",          "Tageszeit"),
            (idx.dayofweek, axes[1], "Wochentag (0=Mo, 6=So)", "Wochentag"),
            (idx.month,     axes[2], "Monat (1=Jan, 12=Dez)",  "Monat"),
        ]
        for values, ax, xlabel, title in configs:
            values.value_counts().sort_index().plot(kind="bar", ax=ax)
            ax.set_title(title)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Anzahl Fälle")
            ax.tick_params(axis="x", rotation=0)
        plt.tight_layout()

    def plot_zero_net_vol_revenue_histograms(self):
        """Histogramme: Erlösverteilung bei Zero-Net-Volume-Trades pro Standort."""
        fig, axes = plt.subplots(3, 4, figsize=(16, 10))
        fig.suptitle("Erlösverteilung bei Zero-Net-Volume-Trades pro Standort", fontsize=13)
        for ax, col in zip(axes.flatten(), self.znv_revenue.columns):
            ax.hist(self.znv_revenue[col].dropna(), bins=30, edgecolor="white")
            ax.axvline(0, color="red", linestyle="--", linewidth=1.2)
            ax.set_title(col)
            ax.set_xlabel("Erlös (€)")
            ax.set_ylabel("Häufigkeit")
        plt.tight_layout()

    # ----------------------------------------------------------
    # Ausgabe
    # ----------------------------------------------------------

    def print_all(self):
        """Gibt alle Analyse-Ergebnisse aus."""
        sep = "=" * 60

        print(sep)
        print("AUFGABE 1: Performance gegenüber ID1/ID3")
        print(sep)
        print("\nAnteil Over-/Underperformance je Standort (%):")
        print(self.performance_count_summary().to_string())
        print("\nØ Spread bei Over-/Underperformance je Standort (€/MWh):")
        print(self.performance_magnitude_summary().to_string())
        print("\nGesamt-Score vs. ID1 (positiv = Outperformance überwiegt):")
        print(self.performance_score().to_string())
        print("\nGesamt-Score vs. ID3 (positiv = Outperformance überwiegt):")
        print(self.performance_score_id3().to_string())
        pnl = self.sum_of_profits_and_losses()
        print("\nSumme Gewinne/Verluste je Standort vs. ID1 (€):")
        print(pnl.filter(like="ID1").to_string())
        print("\nSumme Gewinne/Verluste je Standort vs. ID3 (€):")
        print(pnl.filter(like="ID3").to_string())

        print(f"\n{sep}")
        print("AUFGABE 2: Zero-Net-Volume-Trades")
        print(sep)
        print("\nZusammenfassung pro Standort:")
        print(self.zero_net_vol_summary().to_string())
        mc = self.zero_net_vol_market_conditions()
        print(f"\nØ ID1 bei ZNV-Trades: {mc['id1_mean_at_znv']:.2f} €/MWh"
              f"  (Gesamt-Ø: {mc['id1_mean_overall']:.2f} €/MWh)")
        print(f"Ø Volatilität (1h-Std ID1): {mc['vol_mean_at_znv']:.2f}"
              f"  (Gesamt-Ø: {mc['vol_mean_overall']:.2f})")
        print("\nGleichzeitigkeit (Anzahl Standorte pro Zeitschritt):")
        print(self.zero_net_vol_simultaneity().to_string())


# ============================================================
# Ausführung
# ============================================================

if __name__ == "__main__":
    analysis = IDCAnalysis("data/IDC_Daten.csv")
    analysis.print_all()
    analysis.plot_performance_overview()
    analysis.plot_performance_overview_id3()
    analysis.plot_best_hours()
    analysis.plot_best_weekdays()
    analysis.plot_best_months()
    analysis.plot_zero_net_vol_time_distribution()
    analysis.plot_zero_net_vol_revenue_histograms()
    plt.show()
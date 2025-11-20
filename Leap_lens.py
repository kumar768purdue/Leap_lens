"""
LEAP LENS - Quantitative Risk Assessment Platform
A risk analytics tool for retail investors featuring institutional-grade bond metrics
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from typing import List, Dict, Tuple
import warnings

warnings.filterwarnings('ignore')


class Bond:
    """Represents a bond with its characteristics and risk metrics"""

    def __init__(self, name: str, face_value: float, coupon_rate: float,
                 maturity_years: float, yield_to_maturity: float,
                 frequency: int = 2):
        """
        Initialize a bond

        Args:
            name: Bond identifier
            face_value: Par value of the bond
            coupon_rate: Annual coupon rate (decimal)
            maturity_years: Years to maturity
            yield_to_maturity: Current YTM (decimal)
            frequency: Coupon payments per year (default 2 for semi-annual)
        """
        self.name = name
        self.face_value = face_value
        self.coupon_rate = coupon_rate
        self.maturity_years = maturity_years
        self.ytm = yield_to_maturity
        self.frequency = frequency
        self.coupon_payment = (face_value * coupon_rate) / frequency

    def calculate_price(self) -> float:
        """Calculate the present value (price) of the bond"""
        n_periods = int(self.maturity_years * self.frequency)
        ytm_per_period = self.ytm / self.frequency

        if ytm_per_period == 0:
            return self.face_value + (self.coupon_payment * n_periods)

        # Present value of coupon payments
        pv_coupons = self.coupon_payment * (1 - (1 + ytm_per_period) ** -n_periods) / ytm_per_period

        # Present value of face value
        pv_face = self.face_value / ((1 + ytm_per_period) ** n_periods)

        return pv_coupons + pv_face

    def calculate_macaulay_duration(self) -> float:
        """Calculate Macaulay duration"""
        n_periods = int(self.maturity_years * self.frequency)
        ytm_per_period = self.ytm / self.frequency
        price = self.calculate_price()

        if price == 0:
            return 0

        weighted_cf = 0
        for t in range(1, n_periods + 1):
            if t == n_periods:
                cash_flow = self.coupon_payment + self.face_value
            else:
                cash_flow = self.coupon_payment

            pv_cf = cash_flow / ((1 + ytm_per_period) ** t)
            weighted_cf += (t / self.frequency) * pv_cf

        return weighted_cf / price

    def calculate_modified_duration(self) -> float:
        """Calculate modified duration"""
        mac_duration = self.calculate_macaulay_duration()
        ytm_per_period = self.ytm / self.frequency
        return mac_duration / (1 + ytm_per_period)

    def calculate_convexity(self) -> float:
        """Calculate convexity"""
        n_periods = int(self.maturity_years * self.frequency)
        ytm_per_period = self.ytm / self.frequency
        price = self.calculate_price()

        if price == 0:
            return 0

        convexity_sum = 0
        for t in range(1, n_periods + 1):
            if t == n_periods:
                cash_flow = self.coupon_payment + self.face_value
            else:
                cash_flow = self.coupon_payment

            pv_cf = cash_flow / ((1 + ytm_per_period) ** t)
            convexity_sum += pv_cf * t * (t + 1)

        convexity = convexity_sum / (price * (1 + ytm_per_period) ** 2 * self.frequency ** 2)
        return convexity

    def estimate_price_change(self, yield_change: float) -> Dict[str, float]:
        """
        Estimate price change using duration and convexity

        Args:
            yield_change: Change in yield (decimal, e.g., 0.01 for 1%)

        Returns:
            Dictionary with price change estimates
        """
        current_price = self.calculate_price()
        mod_duration = self.calculate_modified_duration()
        convexity = self.calculate_convexity()

        # Duration-only estimate
        duration_effect = -mod_duration * yield_change * current_price

        # Convexity adjustment
        convexity_effect = 0.5 * convexity * (yield_change ** 2) * current_price

        # Total estimated change
        total_change = duration_effect + convexity_effect
        new_price_estimate = current_price + total_change

        # Calculate actual new price for comparison
        temp_bond = Bond(self.name, self.face_value, self.coupon_rate,
                         self.maturity_years, self.ytm + yield_change, self.frequency)
        actual_new_price = temp_bond.calculate_price()

        return {
            'current_price': current_price,
            'duration_effect': duration_effect,
            'convexity_effect': convexity_effect,
            'estimated_new_price': new_price_estimate,
            'actual_new_price': actual_new_price,
            'estimation_error': actual_new_price - new_price_estimate
        }

    def get_metrics(self) -> Dict[str, float]:
        """Get all bond metrics"""
        return {
            'name': self.name,
            'price': self.calculate_price(),
            'macaulay_duration': self.calculate_macaulay_duration(),
            'modified_duration': self.calculate_modified_duration(),
            'convexity': self.calculate_convexity(),
            'ytm': self.ytm,
            'coupon_rate': self.coupon_rate,
            'maturity': self.maturity_years
        }


class Portfolio:
    """Manages a portfolio of bonds with risk analytics"""

    def __init__(self, name: str = "My Portfolio"):
        self.name = name
        self.bonds: List[Tuple[Bond, float]] = []  # (bond, weight)

    def add_bond(self, bond: Bond, weight: float):
        """Add a bond to the portfolio with a given weight"""
        self.bonds.append((bond, weight))
        self._normalize_weights()

    def _normalize_weights(self):
        """Normalize weights to sum to 1"""
        total_weight = sum(weight for _, weight in self.bonds)
        if total_weight > 0:
            self.bonds = [(bond, weight / total_weight) for bond, weight in self.bonds]

    def get_portfolio_value(self) -> float:
        """Calculate total portfolio value"""
        return sum(bond.calculate_price() * weight for bond, weight in self.bonds)

    def get_portfolio_duration(self) -> float:
        """Calculate portfolio duration (weighted average)"""
        total_value = self.get_portfolio_value()
        if total_value == 0:
            return 0

        weighted_duration = sum(
            bond.calculate_modified_duration() * bond.calculate_price() * weight
            for bond, weight in self.bonds
        )
        return weighted_duration / total_value

    def get_portfolio_convexity(self) -> float:
        """Calculate portfolio convexity (weighted average)"""
        total_value = self.get_portfolio_value()
        if total_value == 0:
            return 0

        weighted_convexity = sum(
            bond.calculate_convexity() * bond.calculate_price() * weight
            for bond, weight in self.bonds
        )
        return weighted_convexity / total_value

    def scenario_analysis(self, yield_changes: List[float]) -> pd.DataFrame:
        """
        Perform scenario analysis across different yield changes

        Args:
            yield_changes: List of yield changes to test (decimal)

        Returns:
            DataFrame with scenario results
        """
        results = []
        current_value = self.get_portfolio_value()
        duration = self.get_portfolio_duration()
        convexity = self.get_portfolio_convexity()

        for dy in yield_changes:
            # Duration estimate
            duration_change = -duration * dy * current_value

            # Convexity adjustment
            convexity_change = 0.5 * convexity * (dy ** 2) * current_value

            # Total estimated change
            estimated_value = current_value + duration_change + convexity_change

            # Calculate actual value
            actual_value = 0
            for bond, weight in self.bonds:
                temp_bond = Bond(bond.name, bond.face_value, bond.coupon_rate,
                                 bond.maturity_years, bond.ytm + dy, bond.frequency)
                actual_value += temp_bond.calculate_price() * weight

            results.append({
                'yield_change_bps': dy * 10000,
                'yield_change_pct': dy * 100,
                'estimated_value': estimated_value,
                'actual_value': actual_value,
                'estimated_pct_change': (estimated_value - current_value) / current_value * 100,
                'actual_pct_change': (actual_value - current_value) / current_value * 100,
                'estimation_error': actual_value - estimated_value
            })

        return pd.DataFrame(results)

    def get_portfolio_summary(self) -> pd.DataFrame:
        """Get summary of all bonds in portfolio"""
        summary = []
        for bond, weight in self.bonds:
            metrics = bond.get_metrics()
            metrics['weight'] = weight
            metrics['portfolio_value_contribution'] = bond.calculate_price() * weight
            summary.append(metrics)

        return pd.DataFrame(summary)


class RiskVisualizer:
    """Visualization tools for portfolio risk analysis"""

    def __init__(self):
        self.style = 'seaborn-v0_8-darkgrid'
        plt.style.use('default')
        sns.set_palette("husl")

    def plot_duration_convexity_map(self, portfolio: Portfolio, figsize=(12, 6)):
        """Plot duration and convexity for each bond in portfolio"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        summary = portfolio.get_portfolio_summary()

        # Duration chart
        colors = sns.color_palette("husl", len(summary))
        ax1.barh(summary['name'], summary['modified_duration'], color=colors)
        ax1.axvline(portfolio.get_portfolio_duration(), color='red',
                    linestyle='--', linewidth=2, label='Portfolio Duration')
        ax1.set_xlabel('Modified Duration (years)', fontsize=12, fontweight='bold')
        ax1.set_title('Bond Duration Analysis', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(axis='x', alpha=0.3)

        # Convexity chart
        ax2.barh(summary['name'], summary['convexity'], color=colors)
        ax2.axvline(portfolio.get_portfolio_convexity(), color='red',
                    linestyle='--', linewidth=2, label='Portfolio Convexity')
        ax2.set_xlabel('Convexity', fontsize=12, fontweight='bold')
        ax2.set_title('Bond Convexity Analysis', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(axis='x', alpha=0.3)

        plt.tight_layout()
        return fig

    def plot_scenario_analysis(self, portfolio: Portfolio,
                               yield_range=(-0.03, 0.03), points=50, figsize=(14, 6)):
        """Plot scenario analysis showing price sensitivity to yield changes"""
        yield_changes = np.linspace(yield_range[0], yield_range[1], points)
        scenarios = portfolio.scenario_analysis(yield_changes)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # Price change plot
        ax1.plot(scenarios['yield_change_bps'], scenarios['actual_pct_change'],
                 'b-', linewidth=2.5, label='Actual Price Change', alpha=0.8)
        ax1.plot(scenarios['yield_change_bps'], scenarios['estimated_pct_change'],
                 'r--', linewidth=2, label='Duration+Convexity Estimate', alpha=0.8)
        ax1.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
        ax1.axvline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
        ax1.fill_between(scenarios['yield_change_bps'],
                         scenarios['actual_pct_change'],
                         alpha=0.3)
        ax1.set_xlabel('Yield Change (bps)', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Portfolio Value Change (%)', fontsize=12, fontweight='bold')
        ax1.set_title('Interest Rate Sensitivity Analysis', fontsize=14, fontweight='bold')
        ax1.legend(loc='best', fontsize=10)
        ax1.grid(True, alpha=0.3)

        # Estimation error plot
        ax2.plot(scenarios['yield_change_bps'], scenarios['estimation_error'],
                 'g-', linewidth=2, alpha=0.8)
        ax2.axhline(0, color='black', linestyle='--', linewidth=0.8)
        ax2.fill_between(scenarios['yield_change_bps'], scenarios['estimation_error'],
                         alpha=0.3, color='green')
        ax2.set_xlabel('Yield Change (bps)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Estimation Error ($)', fontsize=12, fontweight='bold')
        ax2.set_title('Duration-Convexity Approximation Error', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig

    def plot_portfolio_composition(self, portfolio: Portfolio, figsize=(14, 6)):
        """Plot portfolio composition and risk metrics"""
        summary = portfolio.get_portfolio_summary()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # Portfolio weight pie chart
        colors = sns.color_palette("husl", len(summary))
        wedges, texts, autotexts = ax1.pie(summary['weight'],
                                           labels=summary['name'],
                                           autopct='%1.1f%%',
                                           colors=colors,
                                           startangle=90)
        for text in texts:
            text.set_fontsize(10)
            text.set_fontweight('bold')
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(9)
        ax1.set_title('Portfolio Allocation', fontsize=14, fontweight='bold')

        # Risk metrics scatter
        ax2.scatter(summary['modified_duration'], summary['convexity'],
                    s=summary['weight'] * 1000, alpha=0.6, c=colors)

        for idx, row in summary.iterrows():
            ax2.annotate(row['name'],
                         (row['modified_duration'], row['convexity']),
                         fontsize=9, ha='center')

        ax2.set_xlabel('Modified Duration (years)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Convexity', fontsize=12, fontweight='bold')
        ax2.set_title('Risk Profile Map\n(bubble size = portfolio weight)',
                      fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig

    def plot_yield_curve_sensitivity(self, portfolio: Portfolio,
                                     yield_shifts=[-0.02, -0.01, 0, 0.01, 0.02],
                                     figsize=(12, 6)):
        """Show how portfolio value changes with parallel yield curve shifts"""
        results = []

        for shift in yield_shifts:
            new_value = 0
            for bond, weight in portfolio.bonds:
                temp_bond = Bond(bond.name, bond.face_value, bond.coupon_rate,
                                 bond.maturity_years, bond.ytm + shift, bond.frequency)
                new_value += temp_bond.calculate_price() * weight

            pct_change = (new_value - portfolio.get_portfolio_value()) / portfolio.get_portfolio_value() * 100
            results.append({
                'shift_bps': shift * 10000,
                'portfolio_value': new_value,
                'pct_change': pct_change
            })

        df = pd.DataFrame(results)

        fig, ax = plt.subplots(figsize=figsize)

        bars = ax.bar(df['shift_bps'], df['pct_change'],
                      color=['red' if x < 0 else 'green' for x in df['pct_change']],
                      alpha=0.7, edgecolor='black', linewidth=1.5)

        ax.axhline(0, color='black', linestyle='-', linewidth=1)
        ax.set_xlabel('Parallel Yield Curve Shift (bps)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Portfolio Value Change (%)', fontsize=12, fontweight='bold')
        ax.set_title('Yield Curve Sensitivity Analysis', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height,
                    f'{height:.2f}%',
                    ha='center', va='bottom' if height > 0 else 'top',
                    fontweight='bold', fontsize=9)

        plt.tight_layout()
        return fig


def create_sample_portfolio() -> Portfolio:
    """Create a sample portfolio for demonstration"""
    portfolio = Portfolio("Sample Portfolio")

    # Create diverse bonds
    bonds_data = [
        ("2Y Treasury", 1000, 0.02, 2, 0.025, 0.25),
        ("5Y Corporate", 1000, 0.035, 5, 0.04, 0.30),
        ("10Y Treasury", 1000, 0.03, 10, 0.035, 0.25),
        ("30Y Municipal", 1000, 0.04, 30, 0.045, 0.20)
    ]

    for name, face, coupon, maturity, ytm, weight in bonds_data:
        bond = Bond(name, face, coupon, maturity, ytm)
        portfolio.add_bond(bond, weight)

    return portfolio


def print_portfolio_report(portfolio: Portfolio):
    """Print comprehensive portfolio risk report"""
    print("=" * 80)
    print(f"LEAP LENS - QUANTITATIVE RISK ASSESSMENT REPORT")
    print(f"Portfolio: {portfolio.name}")
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    print()

    # Portfolio-level metrics
    print("PORTFOLIO SUMMARY")
    print("-" * 80)
    print(f"Total Portfolio Value: ${portfolio.get_portfolio_value():,.2f}")
    print(f"Portfolio Duration: {portfolio.get_portfolio_duration():.4f} years")
    print(f"Portfolio Convexity: {portfolio.get_portfolio_convexity():.4f}")
    print()

    # Individual bond details
    print("INDIVIDUAL BOND ANALYSIS")
    print("-" * 80)
    summary = portfolio.get_portfolio_summary()
    summary_display = summary[['name', 'price', 'modified_duration', 'convexity',
                               'weight', 'ytm', 'maturity']].copy()
    summary_display.columns = ['Bond', 'Price ($)', 'Duration (yrs)', 'Convexity',
                               'Weight', 'YTM', 'Maturity (yrs)']
    summary_display['Weight'] = summary_display['Weight'].apply(lambda x: f"{x * 100:.1f}%")
    summary_display['YTM'] = summary_display['YTM'].apply(lambda x: f"{x * 100:.2f}%")
    print(summary_display.to_string(index=False))
    print()

    # Risk interpretation
    print("RISK INTERPRETATION")
    print("-" * 80)
    duration = portfolio.get_portfolio_duration()
    convexity = portfolio.get_portfolio_convexity()

    print(f"Interest Rate Sensitivity:")
    print(f"  • For a 1% increase in yields, portfolio value expected to decrease by ~{duration:.2f}%")
    print(f"  • For a 1% decrease in yields, portfolio value expected to increase by ~{duration:.2f}%")
    print(f"  • Convexity of {convexity:.4f} provides cushion against rate increases")
    print()

    # Quick scenario
    print("KEY SCENARIOS")
    print("-" * 80)
    scenarios = portfolio.scenario_analysis([-0.01, 0, 0.01])
    for _, row in scenarios.iterrows():
        print(f"  Yield {'+' if row['yield_change_pct'] >= 0 else ''}{row['yield_change_pct']:.1f}%: "
              f"Portfolio Value ${row['actual_value']:,.2f} "
              f"({'+' if row['actual_pct_change'] >= 0 else ''}{row['actual_pct_change']:.2f}%)")
    print()
    print("=" * 80)


def main():
    """Main demonstration function"""
    print("\n" + "=" * 80)
    print("LEAP LENS - QUANTITATIVE RISK ASSESSMENT PLATFORM")
    print("Institutional-Grade Bond Analytics for Retail Investors")
    print("=" * 80 + "\n")

    # Create sample portfolio
    portfolio = create_sample_portfolio()

    # Generate text report
    print_portfolio_report(portfolio)

    # Create visualizations
    print("\nGenerating visualizations...")
    visualizer = RiskVisualizer()

    # Duration and Convexity Map
    fig1 = visualizer.plot_duration_convexity_map(portfolio)
    plt.savefig('/mnt/user-data/outputs/duration_convexity_map.png', dpi=300, bbox_inches='tight')
    print("✓ Duration-Convexity map saved")

    # Scenario Analysis
    fig2 = visualizer.plot_scenario_analysis(portfolio)
    plt.savefig('/mnt/user-data/outputs/scenario_analysis.png', dpi=300, bbox_inches='tight')
    print("✓ Scenario analysis saved")

    # Portfolio Composition
    fig3 = visualizer.plot_portfolio_composition(portfolio)
    plt.savefig('/mnt/user-data/outputs/portfolio_composition.png', dpi=300, bbox_inches='tight')
    print("✓ Portfolio composition saved")

    # Yield Curve Sensitivity
    fig4 = visualizer.plot_yield_curve_sensitivity(portfolio)
    plt.savefig('/mnt/user-data/outputs/yield_curve_sensitivity.png', dpi=300, bbox_inches='tight')
    print("✓ Yield curve sensitivity saved")

    print("\nAll visualizations generated successfully!")
    print("\nFiles saved to /mnt/user-data/outputs/")

    # Display plots
    plt.show()


if __name__ == "__main__":
    main()
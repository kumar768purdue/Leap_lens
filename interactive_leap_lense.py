"""
LEAP LENS - Interactive Portfolio Builder
Command-line interface for building and analyzing custom bond portfolios
"""

import sys
import os
from Leap_lens import Bond, Portfolio, RiskVisualizer, print_portfolio_report
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt


class InteractiveLeapLens:
    """Interactive interface for portfolio construction and analysis"""
    
    def __init__(self):
        self.portfolio = Portfolio("My Custom Portfolio")
        self.visualizer = RiskVisualizer()
        # Use home directory for outputs
        self.output_dir = os.path.expanduser("~/leap_lens_outputs")
        os.makedirs(self.output_dir, exist_ok=True)
        print(f"Output directory: {self.output_dir}")
        
    def display_menu(self):
        """Display main menu"""
        print("\n" + "="*60)
        print("LEAP LENS - QUANTITATIVE RISK ASSESSMENT")
        print("="*60)
        print("1. Add Bond to Portfolio")
        print("2. View Portfolio Summary")
        print("3. Generate Risk Report")
        print("4. Run Scenario Analysis")
        print("5. Generate All Visualizations")
        print("6. Remove Bond from Portfolio")
        print("7. Load Sample Portfolio")
        print("8. Export Portfolio to CSV")
        print("9. Exit")
        print("="*60)
        
    def add_bond_interactive(self):
        """Interactive bond addition"""
        print("\n--- Add New Bond ---")
        try:
            name = input("Bond Name (e.g., '10Y Treasury'): ").strip()
            if not name:
                print("Error: Bond name cannot be empty")
                return
                
            face_value = float(input("Face Value ($): "))
            coupon_rate = float(input("Annual Coupon Rate (%, e.g., 3.5 for 3.5%): ")) / 100
            maturity = float(input("Years to Maturity: "))
            ytm = float(input("Yield to Maturity (%, e.g., 4.0 for 4.0%): ")) / 100
            weight = float(input("Portfolio Weight (%, e.g., 25 for 25%): ")) / 100
            
            bond = Bond(name, face_value, coupon_rate, maturity, ytm)
            self.portfolio.add_bond(bond, weight)
            
            print(f"\n✓ Successfully added {name} to portfolio")
            print(f"  Price: ${bond.calculate_price():.2f}")
            print(f"  Duration: {bond.calculate_modified_duration():.4f} years")
            print(f"  Convexity: {bond.calculate_convexity():.4f}")
            
        except ValueError as e:
            print(f"Error: Invalid input. Please enter numeric values. ({e})")
        except Exception as e:
            print(f"Error adding bond: {e}")
    
    def view_summary(self):
        """Display portfolio summary"""
        if not self.portfolio.bonds:
            print("\nPortfolio is empty. Add bonds first.")
            return
            
        print("\n" + "-"*60)
        print("PORTFOLIO SUMMARY")
        print("-"*60)
        
        print(f"\nTotal Bonds: {len(self.portfolio.bonds)}")
        print(f"Portfolio Value: ${self.portfolio.get_portfolio_value():,.2f}")
        print(f"Portfolio Duration: {self.portfolio.get_portfolio_duration():.4f} years")
        print(f"Portfolio Convexity: {self.portfolio.get_portfolio_convexity():.4f}")
        print("\nBond Details:")
        
        for idx, (bond, weight) in enumerate(self.portfolio.bonds, 1):
            print(f"\n{idx}. {bond.name}")
            print(f"   Weight: {weight*100:.1f}%")
            print(f"   Price: ${bond.calculate_price():.2f}")
            print(f"   Duration: {bond.calculate_modified_duration():.4f} years")
            print(f"   YTM: {bond.ytm*100:.2f}%")
    
    def generate_report(self):
        """Generate full risk report"""
        if not self.portfolio.bonds:
            print("\nPortfolio is empty. Add bonds first.")
            return
            
        print_portfolio_report(self.portfolio)
    
    def run_scenario_analysis(self):
        """Run custom scenario analysis"""
        if not self.portfolio.bonds:
            print("\nPortfolio is empty. Add bonds first.")
            return
            
        print("\n--- Scenario Analysis ---")
        try:
            min_change = float(input("Minimum yield change (%, e.g., -2 for -2%): ")) / 100
            max_change = float(input("Maximum yield change (%, e.g., 2 for 2%): ")) / 100
            
            scenarios = self.portfolio.scenario_analysis([min_change, 0, max_change])
            
            print("\n" + "-"*70)
            print("SCENARIO RESULTS")
            print("-"*70)
            print(f"{'Yield Change':<15} {'Portfolio Value':<20} {'% Change':<15}")
            print("-"*70)
            
            for _, row in scenarios.iterrows():
                print(f"{row['yield_change_pct']:>6.2f}%        "
                      f"${row['actual_value']:>12,.2f}         "
                      f"{row['actual_pct_change']:>6.2f}%")
            print("-"*70)
            
        except ValueError as e:
            print(f"Error: Invalid input. ({e})")
    
    def generate_all_visualizations(self):
        """Generate and save all visualizations"""
        if not self.portfolio.bonds:
            print("\nPortfolio is empty. Add bonds first.")
            return
            
        print("\nGenerating visualizations...")
        
        try:
            # Duration-Convexity Map
            fig1 = self.visualizer.plot_duration_convexity_map(self.portfolio)
            output_path = os.path.join(self.output_dir, 'duration_convexity_map.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"✓ Duration-Convexity map saved to {output_path}")
            
            # Scenario Analysis
            fig2 = self.visualizer.plot_scenario_analysis(self.portfolio)
            output_path = os.path.join(self.output_dir, 'scenario_analysis.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"✓ Scenario analysis saved to {output_path}")
            
            # Portfolio Composition
            fig3 = self.visualizer.plot_portfolio_composition(self.portfolio)
            output_path = os.path.join(self.output_dir, 'portfolio_composition.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"✓ Portfolio composition saved to {output_path}")
            
            # Yield Curve Sensitivity
            fig4 = self.visualizer.plot_yield_curve_sensitivity(self.portfolio)
            output_path = os.path.join(self.output_dir, 'yield_curve_sensitivity.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"✓ Yield curve sensitivity saved to {output_path}")
            
            print(f"\n✓ All visualizations saved to {self.output_dir}/")
            
        except Exception as e:
            print(f"Error generating visualizations: {e}")
    
    def remove_bond(self):
        """Remove a bond from portfolio"""
        if not self.portfolio.bonds:
            print("\nPortfolio is empty.")
            return
            
        print("\n--- Current Bonds ---")
        for idx, (bond, weight) in enumerate(self.portfolio.bonds, 1):
            print(f"{idx}. {bond.name} ({weight*100:.1f}%)")
        
        try:
            choice = int(input("\nEnter bond number to remove (0 to cancel): "))
            if choice == 0:
                return
            if 1 <= choice <= len(self.portfolio.bonds):
                removed_bond = self.portfolio.bonds.pop(choice - 1)
                self.portfolio._normalize_weights()
                print(f"\n✓ Removed {removed_bond[0].name} from portfolio")
            else:
                print("Invalid bond number")
        except ValueError:
            print("Error: Please enter a valid number")
    
    def load_sample_portfolio(self):
        """Load a pre-configured sample portfolio"""
        self.portfolio = Portfolio("Sample Portfolio")
        
        bonds_data = [
            ("2Y Treasury", 1000, 0.02, 2, 0.025, 0.25),
            ("5Y Corporate", 1000, 0.035, 5, 0.04, 0.30),
            ("10Y Treasury", 1000, 0.03, 10, 0.035, 0.25),
            ("30Y Municipal", 1000, 0.04, 30, 0.045, 0.20)
        ]
        
        for name, face, coupon, maturity, ytm, weight in bonds_data:
            bond = Bond(name, face, coupon, maturity, ytm)
            self.portfolio.add_bond(bond, weight)
        
        print("\n✓ Loaded sample portfolio with 4 bonds")
        self.view_summary()
    
    def export_to_csv(self):
        """Export portfolio to CSV"""
        if not self.portfolio.bonds:
            print("\nPortfolio is empty.")
            return
            
        try:
            summary = self.portfolio.get_portfolio_summary()
            filename = os.path.join(self.output_dir, 'portfolio_summary.csv')
            summary.to_csv(filename, index=False)
            print(f"\n✓ Portfolio exported to {filename}")
        except Exception as e:
            print(f"Error exporting portfolio: {e}")
    
    def run(self):
        """Main application loop"""
        print("\n" + "="*60)
        print("Welcome to LEAP LENS")
        print("Quantitative Risk Assessment for Retail Investors")
        print("="*60)
        
        while True:
            self.display_menu()
            choice = input("\nSelect option (1-9): ").strip()
            
            if choice == '1':
                self.add_bond_interactive()
            elif choice == '2':
                self.view_summary()
            elif choice == '3':
                self.generate_report()
            elif choice == '4':
                self.run_scenario_analysis()
            elif choice == '5':
                self.generate_all_visualizations()
            elif choice == '6':
                self.remove_bond()
            elif choice == '7':
                self.load_sample_portfolio()
            elif choice == '8':
                self.export_to_csv()
            elif choice == '9':
                print("\nThank you for using LEAP LENS!")
                break
            else:
                print("\nInvalid option. Please select 1-9.")
            
            input("\nPress Enter to continue...")


if __name__ == "__main__":
    app = InteractiveLeapLens()
    app.run()

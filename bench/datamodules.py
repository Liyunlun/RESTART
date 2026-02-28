from typing import Optional, Any

import json
from pathlib import Path

import numpy as np
import pandas as pd
import h5py
import datasets
from huggingface_hub import snapshot_download
from sklearn.model_selection import train_test_split

from .dataclasses import Equation, Problem

import warnings

REPO_ID = "nnheui/llm-srbench"

def _download(repo_id):
    return snapshot_download(repo_id=repo_id, repo_type="dataset")

class TransformedFeynmanDataModule:
    def __init__(self):
        self._dataset_dir = None
        self._dataset_identifier = 'lsr_transform'
    
    def setup(self):
        self._dataset_dir = Path(_download(repo_id=REPO_ID))
        ds = datasets.load_dataset(REPO_ID)['lsr_transform']
        sample_h5file_path = self._dataset_dir / "lsr_bench_data.hdf5"
        self.problems = []
        with h5py.File(sample_h5file_path, "r") as sample_file:
            for e in ds:
                samples = {k:v[...].astype(np.float64) for k,v in sample_file[f'/lsr_transform/{e["name"]}'].items()}
                self.problems.append(Problem(dataset_identifier=self._dataset_identifier,
                                        equation_idx = e['name'],
                                        gt_equation=Equation(
                                            symbols=e['symbols'],
                                            symbol_descs=e['symbol_descs'],
                                            symbol_properties=e['symbol_properties'],
                                            expression=e['expression'],
                                        ),
                                        samples=samples)
                )
        self.name2id = {p.equation_idx: i for i,p in enumerate(self.problems)}

    @property
    def name(self):
        return "LSR_Transform"

class SynProblem(Problem):
    @property
    def train_samples(self):
        return self.samples['train_data']
    
    @property
    def test_samples(self):
        return self.samples['id_test_data']
    
    @property
    def ood_test_samples(self):
        return self.samples['ood_test_data']

class BaseSynthDataModule:
    def __init__(self, dataset_identifier, short_dataset_identifier, root, default_symbols = None, default_symbol_descs=None):
        self._dataset_dir = Path(root)
        self._dataset_identifier = dataset_identifier
        self._short_dataset_identifier = short_dataset_identifier
        self._default_symbols = default_symbols
        self._default_symbol_descs = default_symbol_descs
    
    def setup(self):
        self._dataset_dir = Path(_download(repo_id=REPO_ID))
        ds = datasets.load_dataset(REPO_ID)[f'lsr_synth_{self._dataset_identifier}']
        sample_h5file_path = self._dataset_dir / "lsr_bench_data.hdf5"
        self.problems = []
        with h5py.File(sample_h5file_path, "r") as sample_file:
            for e in ds:
                samples = {k:v[...].astype(np.float64) for k,v in sample_file[f'/lsr_synth/{self._dataset_identifier}/{e["name"]}'].items()}
                self.problems.append(Problem(dataset_identifier=self._dataset_identifier,
                                        equation_idx = e['name'],
                                        gt_equation=Equation(
                                            symbols=e['symbols'],
                                            symbol_descs=e['symbol_descs'],
                                            symbol_properties=e['symbol_properties'],
                                            expression=e['expression'],
                                        ),
                                        samples=samples)
                )
        self.name2id = {p.equation_idx: i for i,p in enumerate(self.problems)}

    
        self.name2id = {p.equation_idx: i for i,p in enumerate(self.problems)}

    @property
    def name(self):
        return self._dataset_identifier

class MatSciDataModule(BaseSynthDataModule):
    def __init__(self, root):
        super().__init__("matsci", "MatSci", root)

class ChemReactKineticsDataModule(BaseSynthDataModule):
    def __init__(self, root):
        super().__init__("chem_react", "CRK", root,
                         default_symbols=['dA_dt', 't', 'A'],
                         default_symbol_descs=['Rate of change of concentration in chemistry reaction kinetics', 'Time', 'Concentration at time t'])
        
class BioPopGrowthDataModule(BaseSynthDataModule):
    def __init__(self, root):
        super().__init__("bio_pop_growth", "BPG", root,
                         default_symbols=['dP_dt', 't', 'P'],
                         default_symbol_descs=['Population growth rate', 'Time', 'Population at time t'])
        
class PhysOscilDataModule(BaseSynthDataModule):
    def __init__(self, root):
        super().__init__("phys_osc", "PO", root,
                         default_symbols=['dv_dt', 'x', 't', 'v'],
                         default_symbol_descs=['Acceleration in Nonl-linear Harmonic Oscillator', 'Position at time t', 'Time', 'Velocity at time t'])

class NatureEnergyDataModule:
    def __init__(self, csv_path):
        self.csv_path = Path(csv_path)
        self.problems = []
        self.name2id = {}
        self._dataset_identifier = 'nature_energy'
    
    def setup(self):
        # Load CSV data
        df = pd.read_csv(self.csv_path)
        
        # Define symbols for the energy-speed relationship
        all_symbols = ['speed', 'Delta', 'mass']
        
        # Create symbol descriptions
        symbol_descs = [
            'speed: velocity of probability flow in the classically forbidden region, expressed in km/s',
            'Delta: energy difference $\Delta = E - V_{0} + \hbar J_{0}$ expressed in meV',
            'mass: particle mass in kg'
        ]
        
        # Create symbol properties (O = output/target, V = variable/input)
        symbol_properties = ['O', 'V', 'V']
        
        # Extract data columns (handle potential whitespace in column names)
        df.columns = df.columns.str.strip()  # Remove leading/trailing whitespace
        Delta_orig = df['Delta (meV)'].values.astype(np.float64)  # Original input variable
        speed_orig = df['speed (km/s)'].values.astype(np.float64)  # Original response variable
        mass_orig = df['mass (kg)'].values.astype(np.float64)  # Mass input variable
        
        # Training data: Use only the original given data
        # Data format: [speed, Delta, mass]
        train_data = np.column_stack([speed_orig, Delta_orig, mass_orig])
        
        # Test data: Generate within original data range using ground truth formula
        # Get the ranges from original data
        delta_min, delta_max = Delta_orig.min(), Delta_orig.max()
        mass_min, mass_max = mass_orig.min(), mass_orig.max()
        
        # Generate test data within observed range
        n_test = 100
        np.random.seed(42)  # For reproducibility
        test_Delta = np.random.uniform(delta_min, delta_max, n_test)
        test_mass = np.random.uniform(mass_min, mass_max, n_test)
        
        # Calculate speed using ground truth formula: v = sqrt((2*abs(delta))/m)
        # Convert delta from meV to Joules: 1 meV = 1.602176634e-22 J
        meV_to_J = 1.602176634e-22
        test_speed = np.sqrt((2 * np.abs(test_Delta * meV_to_J)) / test_mass) / 1000  # Convert m/s to km/s
        
        test_data = np.column_stack([test_speed, test_Delta, test_mass])
        
        # OOD test data: Generate in extended ranges (-0.5 to -0.4) and (0.4 to 0.5)
        n_ood = 100
        np.random.seed(43)  # Different seed for OOD
        
        # Generate OOD delta values in extended ranges
        n_ood_neg = n_ood // 2
        n_ood_pos = n_ood - n_ood_neg
        
        ood_Delta_neg = np.random.uniform(-0.5, -0.4, n_ood_neg)
        ood_Delta_pos = np.random.uniform(0.4, 0.5, n_ood_pos)
        ood_Delta = np.concatenate([ood_Delta_neg, ood_Delta_pos])
        
        # Generate mass values within the same range as original data for OOD
        ood_mass = np.random.uniform(mass_min, mass_max, n_ood)
        
        # Calculate OOD speed using ground truth formula
        ood_speed = np.sqrt((2 * np.abs(ood_Delta * meV_to_J)) / ood_mass) / 1000  # Convert m/s to km/s
        
        ood_test_data = np.column_stack([ood_speed, ood_Delta, ood_mass])
        
        samples = {
            'train': train_data,
            'test': test_data,
            'ood_test': ood_test_data
        }
        
        # Create a single problem for the energy-speed relationship
        equation_name = "energy_speed_relationship"
        
        # Create symbolic expression with ground truth formula
        expression = f"speed = sqrt((2 * abs(Delta * {meV_to_J}) / mass) / 1000)"
        
        # Create equation object
        equation = Equation(
            symbols=all_symbols,
            symbol_descs=symbol_descs,
            symbol_properties=symbol_properties,
            expression=expression        
        )
        
        # Create problem object
        problem = Problem(
            dataset_identifier=self._dataset_identifier,
            equation_idx=equation_name,
            gt_equation=equation,
            samples=samples
        )
        
        self.problems.append(problem)
        self.name2id = {p.equation_idx: i for i, p in enumerate(self.problems)}
        print(f"Generated 1 quantum tunneling velocity problem:")
        print(f"  Training: {len(train_data)} original data points")
        print(f"  Test: {len(test_data)} generated points (Delta range: {delta_min:.3f} to {delta_max:.3f} meV)")
        print(f"  OOD: {len(ood_test_data)} generated points (Delta ranges: -0.5 to -0.4 and 0.4 to 0.5 meV)")
        print(f"  Mass range: {mass_min:.2e} to {mass_max:.2e} kg")
        print(f"  Variables: speed (output), Delta (input), mass (input)")
    
    @property
    def name(self):
        return "Nature_Energy_Speed"

class NatureSRDataModule:
    def __init__(self, csv_path):
        self.csv_path = Path(csv_path)
        self.problems = []
        self.name2id = {}
        self._dataset_identifier = 'nature_sr'
    
    def setup(self):
        # Load CSV data
        df = pd.read_csv(self.csv_path)
        
        # Parse column names and map to correct symbols
        # Header: k*fh, k*ff, Nf*,bf,N_s,L(N_s)
        # Mapping to correct names based on power law aggregation abundance model
        columns = df.columns.tolist()
        
        # Define the correct symbol mapping
        symbol_mapping = {
            ' k*fh': 'k_fh_star',    # k^*_{fh} - heterospecific aggregation index
            ' k*ff': 'k_ff_star',    # k^*_{ff} - conspecific aggregation index  
            ' Nf*': 'N_f_star',      # N_{f^*} - observed reference abundance
            'bf': 'b_f',             # b_f - scaling exponent
            'N_s': 'N_f',            # N_f - focal species abundance
            'L(N_s)': 'L_N_f'        # L(N_f) - corrected aggregation (response)
        }
        
        # Create the correct symbols list (bf and N_f are now constants)
        all_symbols = ['L_N_f', 'k_ff_star', 'k_fh_star', 'N_f_star']
        
        # Create symbol descriptions (bf and N_f=10 are now constant parameters)
        symbol_descs = [
            'L_N_f: corrected aggregation at for focal species at abundance N_f=10 (response variable)',
            'k_ff_star: conspecific aggregation index observed for the focal species',
            'k_fh_star: heterospecific aggregation index observed for the focal species',
            'N_f_star: observed reference abundance of the focal species'
        ]
        
        # Create symbol properties (O = output/target, V = variable/input)
        symbol_properties = ['O', 'V', 'V', 'V']
        
        # Group data by bf value to create different problems
        grouped = df.groupby('bf')
        
        for problem_idx, (bf_value, group_df) in enumerate(grouped):
            equation_name = f"EQ{problem_idx:02d}"
            
            # Rearrange data according to the correct symbol order
            # Original CSV order: k*fh, k*ff, Nf*, bf, N_s, L(N_s)
            # Target order: L_N_f, k_ff_star, k_fh_star, N_f_star (N_f=10 and bf are constants)
            
            L_N_f = group_df['L(N_s)'].values.astype(np.float64)          # Response variable
            k_ff_star = group_df[' k*ff'].values.astype(np.float64)       # Conspecific aggregation
            k_fh_star = group_df[' k*fh'].values.astype(np.float64)       # Heterospecific aggregation  
            N_f_star = group_df[' Nf*'].values.astype(np.float64)         # Reference abundance
            # N_f = 10 (constant, not included in data)
            
            # Generate additional data points within the observed ranges
            # Get the ranges of each variable from the original data
            k_ff_min, k_ff_max = k_ff_star.min(), k_ff_star.max()
            k_fh_min, k_fh_max = k_fh_star.min(), k_fh_star.max()
            nf_star_min, nf_star_max = N_f_star.min(), N_f_star.max()
            
            # Generate 2000 data points by sampling uniformly within observed ranges
            n_generated = 2000
            np.random.seed(42 + problem_idx)  # Consistent seed for reproducibility
            
            # Generate random samples within the observed ranges
            gen_k_ff_star = np.random.uniform(k_ff_min, k_ff_max, n_generated)
            gen_k_fh_star = np.random.uniform(k_fh_min, k_fh_max, n_generated)
            gen_N_f_star = np.random.uniform(nf_star_min, nf_star_max, n_generated)
            
            # Calculate corresponding L_N_f values using the ground truth formula
            # L_N_f = (k_ff_star - k_fh_star) * (10 / N_f_star) ** bf_value
            gen_L_N_f = (gen_k_ff_star - gen_k_fh_star) * (10 / gen_N_f_star) ** bf_value
            
            # Combine generated data in the correct order: [L_N_f, k_ff_star, k_fh_star, N_f_star]
            all_data = np.column_stack([gen_L_N_f, gen_k_ff_star, gen_k_fh_star, gen_N_f_star])
            
            # Split with train/test from same distribution and OOD based on L_N_f values
            # Sort data by L_N_f (first column) to identify extreme values for OOD
            sorted_indices = np.argsort(all_data[:, 0])  # Sort by L_N_f values
            sorted_data = all_data[sorted_indices]
            
            # With 2000 generated data points, use standard train/test/ood split
            # Strategy: 
            # 1. Reserve top 20% (highest L_N_f values) for OOD test
            # 2. Split remaining 80% randomly into train (75%) and test (25%)
            n_samples = len(sorted_data)
            
            # Take top 20% (highest L_N_f values) for OOD test  
            ood_cutoff = int(0.8 * n_samples)
            ood_test_data = sorted_data[ood_cutoff:]
            
            # Remaining 80% for train/test split (same distribution)
            remaining_data = sorted_data[:ood_cutoff]
            
            # Random split of remaining data: 75% train, 25% test
            train_data, test_data = train_test_split(
                remaining_data, test_size=0.25, random_state=42 + problem_idx
            )
            
            samples = {
                'train': train_data,
                'test': test_data,
                'ood_test': ood_test_data
            }
            
            # Create the correct symbolic expression with bf and N_f as specific constants
            expression = f'(k_ff_star - k_fh_star) * (10 / N_f_star) ** {bf_value}'
            
            # Create equation object
            equation = Equation(
                symbols=all_symbols,
                symbol_descs=symbol_descs,
                symbol_properties=symbol_properties,
                expression=expression,
                desc=f"Power law aggregation abundance model for b_f={bf_value:.5f}"
            )
            
            # Create problem object
            problem = Problem(
                dataset_identifier=self._dataset_identifier,
                equation_idx=equation_name,
                gt_equation=equation,
                samples=samples
            )
            
            self.problems.append(problem)
        
        self.name2id = {p.equation_idx: i for i, p in enumerate(self.problems)}
        print(f"Generated {len(self.problems)} power law aggregation abundance problems with 2000 data points each")
    
    @property
    def name(self):
        return "Power_Law_Aggregation_Abundance"


class NatureIceDataModule:
    """Data module for incipient-motion velocity in open-channel flow (nature_ice dataset)."""
    
    def __init__(self):
        self._dataset_identifier = "Nature_Ice"
        self.problems = []
        self.name2id = {}
    
    def setup(self):
        """Setup the ice dataset for incipient-motion velocity."""
        
        # Define symbols and their properties
        all_symbols = ['U_c', 'd', 'H']
        symbol_descs = [
            'U_c: incipient-motion velocity in open-channel flow (m/s)',
            'd: median grain size of the bed sediment (mm)', 
            'H: mean water depth of the open-channel flow (m)'
        ]
        symbol_properties = ['O', 'V', 'V']  # Output, Variable, Variable
        
        # Generate training data within original ranges
        # d: 0.32-1.32 mm -> 0.00032-0.00132 m
        # H: 0.1-0.5 m
        n_train = 500
        np.random.seed(42)
        
        d_train = np.random.uniform(0.32, 1.32, n_train)  # mm
        H_train = np.random.uniform(0.1, 0.2, n_train)  # m
        
        # Calculate U_c using ground truth formula
        # U_c = (H/d)^(1/7) * (29.04*d + 0.00000060510 * (10 + H)/(d^0.72))^(1/2)
        # Note: d in the formula should be in mm, so we convert back
        d_m_train = d_train * 1e-3  # Convert m back to mm for formula
        U_c_train = ((H_train / d_m_train) ** (1/7)) * \
                    ((29.04 * d_m_train + 0.00000060510 * (10 + H_train) / (d_m_train ** 0.72)) ** 0.5)
        
        # Generate test data within same ranges
        n_test = 200
        d_test = np.random.uniform(0.32, 1.32, n_test)
        H_test = np.random.uniform(0.1, 0.2, n_test)
        d_m_test = d_test * 1e-3
        U_c_test = ((H_test / d_m_test) ** (1/7)) * \
                   ((29.04 * d_m_test + 0.00000060510 * (10 + H_test) / (d_m_test ** 0.72)) ** 0.5)
        
        # Generate OOD data with extended ranges
        # d: 1.32-2 mm -> 0.00132-0.002 m
        # H: 0.5-1 m
        n_ood = 100
        d_ood = np.random.uniform(1.32, 2, n_ood)
        H_ood = np.random.uniform(0.2, 0.5, n_ood)
        d_m_ood = d_ood * 1e-3
        U_c_ood = ((H_ood / d_m_ood) ** (1/7)) * \
                  ((29.04 * d_m_ood + 0.00000060510 * (10 + H_ood) / (d_m_ood ** 0.72)) ** 0.5)
        
        # Combine all data
        all_U_c = np.concatenate([U_c_train, U_c_test, U_c_ood])
        all_d = np.concatenate([d_train, d_test, d_ood])
        all_H = np.concatenate([H_train, H_test, H_ood])
        
        # Create data array: [U_c, d, H]
        all_data = np.column_stack([all_U_c, all_d, all_H])
        
        # Create samples dictionary
        samples = {
            'train': all_data[:n_train],
            'test': all_data[n_train:n_train+n_test],
            'ood_test': all_data[n_train+n_test:]
        }
        
        # Ground truth expression (with unit conversion)
        # Note: In the expression, d needs to be converted from m to mm
        expression = '((H / (d * 1e-3)) ** (1/7)) * ((29.04 * (d * 1e-3) + 0.00000060510 * (10 + H) / ((d * 1e-3) ** 0.72)) ** 0.5)'
        
        # Create equation object
        equation = Equation(
            symbols=all_symbols,
            symbol_descs=symbol_descs,
            symbol_properties=symbol_properties,
            expression=expression        
        )
        
        # Create problem object
        problem = Problem(
            dataset_identifier=self._dataset_identifier,
            equation_idx="nature-incipient-motion",
            gt_equation=equation,
            samples=samples
        )
        
        self.problems.append(problem)
        self.name2id = {p.equation_idx: i for i, p in enumerate(self.problems)}
        
        print(f"Generated 1 incipient-motion velocity problem:")
        print(f"  Training: {n_train} data points (d: 0.32-1.32mm, H: 0.1-0.5m)")
        print(f"  Test: {n_test} data points (d: 0.32-1.32mm, H: 0.1-0.5m)")
        print(f"  OOD: {n_ood} data points (d: 1.32-2mm, H: 0.5-1m)")
        print(f"  Variables: U_c (output), d (input), H (input)")
        print(f"Total number of problems: {len(self.problems)}")
    
    @property
    def name(self):
        return "Nature_Ice"

class AmplitudeLCDataModule:
    """
    Data module that generates synthetic samples for a nonlinear steady-state
    amplitude model N2 = amplitude_LC(G, phi).

    It evaluates the analytical amplitude model on random samples of:
      - G   : gain in dB (in-distribution range)
      - phi : phase in radians (in-distribution range)
    and returns train/test/OOD splits compatible with SRBench-style pipelines.
    """

    def __init__(
        self,
        gain_range=(4.0, 8.4),
        phase_range=(0.0, 2 * np.pi),
        n_train=5000,
        n_test=1000,
        n_ood=1000,
        ood_margin=2.0,
    ):
        """
        Parameters
        ----------
        gain_range : tuple(float, float)
            In-distribution range of gain G (in dB), e.g. (4.0, 8.4).
        phase_range : tuple(float, float)
            In-distribution range of phase phi (in radians), e.g. (0.0, 2*pi).
        n_train : int
            Number of in-distribution training samples.
        n_test : int
            Number of in-distribution test samples.
        n_ood : int
            Number of OOD samples.
        ood_margin : float
            How far the OOD gain extends beyond the in-distribution gain_range
            on each side. OOD gain is sampled only outside gain_range, in
            [G_min - ood_margin, G_min) and (G_max, G_max + ood_margin].
        """
        self.gain_range = gain_range
        self.phase_range = phase_range

        self.n_train = n_train
        self.n_test = n_test
        self.n_ood = n_ood
        self.ood_margin = ood_margin

        self._dataset_identifier = "amplitude_LC"
        self.problems = []
        self.name2id = {}

    # ------------------------------------------------------------------
    # Core analytical model: amplitude_LC(gain, phase) with all constants
    # directly substituted as numeric values.
    # ------------------------------------------------------------------
    def amplitude_LC(self, gain, phase):
        """
        Analytical steady-state amplitude model N2 = amplitude_LC(gain, phase),

        where all physical constants (kappa_c, omega1, h_bar, alpha_sat,
        b_amp, kappa_readout, kappa_int_1, kappa_drive) have already been
        substituted with their numeric values:

          omega1        = 6.028e9
          kappa_drive   = 2.5e6
          kappa_readout = 2.3e6
          kappa_int_1   = 4.1e6
          kappa_c       = 8.7e6
          h_bar         = 1.054571817e-34
          b_amp         = 8.6e-3
          P_sat         = 0.9981e-3
          alpha_sat     = P_sat / (h_bar * omega1 * kappa_c)
                        ≈ 1.8047000569720555e14
        """
        num = (
            10.0 ** (gain / 20.0)
            * (1.0 + np.sin(phase / 2.0))
            * (
                (8.7e6 ** 2) * 6.028e9 * 1.054571817e-34 * 1.8047000569720555e14
                + 8.7e6 * 8.6e-3
            )
            - 2.0 * 8.6e-3 * (8.7e6 + 2.3e6 + 4.1e6)
        )
        den = (
            2.0 * 8.7e6 * 6.028e9 * 1.054571817e-34 * (8.7e6 + 2.5e6 + 4.1e6)
        )
        return num / den

    def setup(self):
        # =========================
        # 1. In-distribution samples
        # =========================
        G_min, G_max = self.gain_range
        PH_min, PH_max = self.phase_range

        # In-distribution train/test in [G_min, G_max] x [PH_min, PH_max]
        G_train = np.random.uniform(G_min, G_max, size=self.n_train)
        PH_train = np.random.uniform(PH_min, PH_max, size=self.n_train)

        G_test = np.random.uniform(G_min, G_max, size=self.n_test)
        PH_test = np.random.uniform(PH_min, PH_max, size=self.n_test)

        # =========================
        # 2. OOD samples: gain strictly outside [G_min, G_max]
        # =========================
        n_left = self.n_ood // 2
        n_right = self.n_ood - n_left

        left_low = G_min - self.ood_margin
        left_high = G_min
        right_low = G_max
        right_high = G_max + self.ood_margin

        G_ood_left = np.random.uniform(left_low, left_high, size=n_left)
        G_ood_right = np.random.uniform(right_low, right_high, size=n_right)
        G_ood = np.concatenate([G_ood_left, G_ood_right], axis=0)

        # Phase for OOD still sampled in the in-distribution phase range
        PH_ood = np.random.uniform(PH_min, PH_max, size=self.n_ood)

        # =========================
        # 3. Compute outputs using amplitude_LC
        # =========================
        Y_train = self.amplitude_LC(G_train, PH_train)
        Y_test = self.amplitude_LC(G_test, PH_test)
        Y_ood = self.amplitude_LC(G_ood, PH_ood)

        samples = {
            "train": np.column_stack([Y_train, G_train, PH_train]),
            "test": np.column_stack([Y_test, G_test, PH_test]),
            "ood_test": np.column_stack([Y_ood, G_ood, PH_ood]),
        }

        # =========================
        # 4. Symbol metadata
        # =========================
        symbols = ["N2", "G", "phi"]

        symbol_descs = [
            "N2: steady-state output intensity of a nonlinear driven system. "
            "It represents the squared amplitude of the system's long-time "
            "response after gain, loss, and nonlinear saturation reach equilibrium.",
            "G: externally controlled gain parameter expressed in decibels (dB). "
            "It determines the amplification level in the system and influences "
            "the magnitude of the steady-state response.",
            "phi: tunable phase parameter (in radians) that modifies interference "
            "within the system. Adjusting this phase changes how constructive or "
            "destructive interference shapes the final steady-state intensity.",
        ]

        symbol_properties = ["O", "V", "V"]

        # =========================
        # 5. Ground-truth expression
        #    (same structure as amplitude_LC, all constants substituted)
        # =========================
        expression = (
            "N2 = ("
            "10**(G/20.0) * (1.0 + sin(phi/2.0)) * "
            "("
            "(8.7e6**2) * 6.028e9 * 1.054571817e-34 * 1.8047000569720555e14 "
            "+ 8.7e6 * 8.6e-3"
            ") "
            "- 2.0 * 8.6e-3 * (8.7e6 + 2.3e6 + 4.1e6)"
            ") / "
            "("
            "2.0 * 8.7e6 * 6.028e9 * 1.054571817e-34 * (8.7e6 + 2.5e6 + 4.1e6)"
            ")"
        )

        eq = Equation(
            symbols=symbols,
            symbol_descs=symbol_descs,
            symbol_properties=symbol_properties,
            expression=expression,
        )

        problem = Problem(
            dataset_identifier=self._dataset_identifier,
            equation_idx="amplitude_LC_problem",
            gt_equation=eq,
            samples=samples,
        )

        self.problems = [problem]
        self.name2id = {"amplitude_LC_problem": 0}

    @property
    def name(self):
        return self._dataset_identifier

def get_datamodule(name, root_folder):
    if name == 'bio_pop_growth':
        root = root_folder or "datasets/lsr-synth-bio"
        return BioPopGrowthDataModule(root)
    elif name == 'chem_react':
        root = root_folder or "datasets/lsr-synth-chem"
        return ChemReactKineticsDataModule(root)
    elif name == 'matsci':
        root = root_folder or "datasets/lsr-synth-matsci"
        return MatSciDataModule(root)
    elif name == 'phys_osc':
        root = root_folder or "datasets/lsr-synth-phys"
        return PhysOscilDataModule(root)
    elif name == 'nature_sr':
        csv_path = root_folder or "nature_SR_dataset.csv"
        return NatureSRDataModule(csv_path)
    elif name == 'nature_energy':
        csv_path = root_folder or "nature_energe.csv"
        return NatureEnergyDataModule(csv_path)
    elif name == 'nature_ice':
        return NatureIceDataModule()
    elif name == 'amplitude_lc':
        return AmplitudeLCDataModule()
    # elif name == 'feynman':
    #     return FeynmanDataModule()
    elif name == 'lsrtransform':
        return TransformedFeynmanDataModule()
    else:
        raise ValueError(f"Unknown datamodule name: {name}")
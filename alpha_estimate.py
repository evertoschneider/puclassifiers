import traceback
import logging
import numpy as np

import statsmodels.api as sm
import statsmodels.nonparametric.bandwidths as bw

import scipy.stats as stats
from scipy.optimize import minimize_scalar, differential_evolution

def interquartile_range(probs):
    q3, q1 = np.percentile(probs, [75, 25])
    return q3 - q1

def nearest_power_two(v: int):
    lower = 2 ** np.floor(np.log2(v))
    upper = 2 ** np.ceil(np.log2(v))

    if v - lower < upper - v:
        return lower
    else:
        return upper

def compute_bin_count(probabilities, bin_method="scott"):

    n_bins = None
    lp = len(probabilities)

    if bin_method == "square_root":
        n_bins = nearest_power_two(np.sqrt(lp))
    elif bin_method == "sturges":
        n_bins = np.ceil(np.log2(lp)) + 1
    elif bin_method == "rice":
        n_bins = nearest_power_two(2 * lp ** (1 / 3))
    elif bin_method == "scott":
        h = 3.5 * np.std(probabilities) / lp ** (1 / 3)
        n_bins = nearest_power_two((max(probabilities) - min(probabilities)) / h)
    elif bin_method == "fd":
        h = 2 * interquartile_range(probabilities) / lp ** (1 / 3)
        n_bins = nearest_power_two((max(probabilities) - min(probabilities)) / h)
    else:
        traceback.print_stack()
        logging.error("Invalid bin computation method provided")
        exit(-1)

    return n_bins

def compute_hist_pdf(prbs, n_bins):
    bins = np.linspace(0, 1, n_bins + 1)
    hdensity, _ = np.histogram(prbs, bins=bins, density=True)
    return hdensity / sum(hdensity)

def beta_kernel(v_bins, data=None, lmbda=None):

    if data is None or lmbda is None:
        traceback.print_stack()
        logging.error("Data/BW are missing")
        exit(-1)
    else:
        return np.asarray([np.mean(stats.beta.pdf(data, bn / lmbda + 1, (1 - bn) / lmbda + 1)) for bn in v_bins])

def compute_beta_kernel_density(probabilities, n_bins=512, bandwidth=0.01):

    x = np.linspace(0, 1, n_bins)
    bpdf = beta_kernel(x, data=probabilities, lmbda=bandwidth)
    bpdf = bpdf / sum(bpdf)
    return x, bpdf

def minimize_mse(b, probabilities, n_bins, hdensity):
    _, kdensity = compute_beta_kernel_density(probabilities, n_bins=n_bins, bandwidth=b)
    return np.mean(pow(kdensity - hdensity, 2))

def err_function(estrange, unlab_kde=None, case_kde=None):
    if unlab_kde is None or case_kde is None:
        traceback.print_stack()
        logging.error("unlabeled/case density is not provided")
        exit(-1)
    else:
        return np.asarray([(unlab_kde - case_kde * z).min() for z in estrange])

class PositiveFractionEstimation:
    def __init__(self, bin_method="scott", lower_bandwidth=0.01, upper_bandwidth=0.5, bandwidth_method="hist", optimization="global"):
        self.bin_method = bin_method
        self.lower_bandwidth = lower_bandwidth
        self.upper_bandwidth = upper_bandwidth
        self.bandwidth_method = bandwidth_method
        self.optimization = optimization
        self.estrange = [i / 10000 for i in range(10000)]

    def estimate_positive_fraction_in_unlabeled(self, probabilities, targets):

        idx0 = np.where(targets == 0)[0]
        idx1 = np.where(targets == 1)[0]
        probs0 = probabilities[idx0]
        probs1 = probabilities[idx1]

        n_bins = min(512, int(compute_bin_count(probabilities, self.bin_method)))

        if self.bandwidth_method in ['ucv', 'nrd', 'nrd0']:
            bandwidth = self.calculate_bandwidth(probabilities)
        elif self.bandwidth_method == "hist":
            bandwidth = self.calculate_bandwidth_hist(probabilities, n_bins)
        else:
            traceback.print_stack()
            logging.error("wrong bandwidth method")
            exit(-1)

        x, casey = compute_beta_kernel_density(probs1, n_bins=n_bins, bandwidth=bandwidth)
        _, unlaby = compute_beta_kernel_density(probs0, n_bins=n_bins, bandwidth=bandwidth)
        epsilon = 1e-10 if abs(min(casey)) == 0 else abs(min(casey))
        unlabyk = unlaby[x > 0.5]
        caseyk = casey[x > 0.5]

        err = err_function(self.estrange, unlab_kde=unlabyk, case_kde=caseyk)
        estrange1 = self.estrange[1:]
        d = np.diff(np.log10(abs(err) + epsilon)) / np.diff(self.estrange)

        i = np.where(abs(np.diff(d)) == max(abs(np.diff(d))))[0][0]
        return estrange1[i]

    def calculate_bandwidth(self, data):

        # bandwidth = None

        if self.bandwidth_method == "ucv":
            kde = sm.nonparametric.KDEMultivariate(data, var_type='c', bw='cv_ls')
            bandwidth = kde.bw[0]
        # elif self.bw_method == "bcv":
        #     bandwidth = utils.bw_bcv(data)[0]
        # ToDo confirmar que scott é equivamente ao nrd
        elif self.bandwidth_method == "nrd":
            bandwidth = bw.bw_scott(data)
        # ToDo confirmar que bw_silverman é equivamente ao nrd0
        elif self.bandwidth_method == "nrd0":
            bandwidth = bw.bw_silverman(data)
        else:
            traceback.print_stack()
            logging.error("wrong R method to calculate bandwidth")
            exit(-1)

        return bandwidth

    def calculate_bandwidth_hist(self, data, bin_count):

        hist_dens = compute_hist_pdf(data, bin_count)

        if self.optimization == "local":
            ret = minimize_scalar(minimize_mse, args=(data, bin_count, hist_dens), bounds=(self.lower_bandwidth, self.upper_bandwidth), method='Bounded')
            bandwidth = ret.x
        elif self.optimization == "global":
            lower = [self.lower_bandwidth]
            upper = [self.upper_bandwidth]

            ret = differential_evolution(minimize_mse, bounds=list(zip(lower, upper)), args=(data, bin_count, hist_dens))
            bandwidth = ret.x[0]
        else:
            traceback.print_stack()
            logging.error("wrong optimization method. it should be global or local")
            exit(-1)

        return bandwidth

"""A/B test analysis with the two-proportion z-test.

Compares conversion rates between a control and a variant,
reports whether the difference is statistically significant,
how large it is in practical terms, and how many users a
future test needs to detect a given effect reliably.
"""

import math


def normal_cdf(z):
    """Standard normal cumulative distribution via the error function."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def two_proportion_ztest(success_a, n_a, success_b, n_b):
    """Z statistic and two-sided p-value for two conversion rates."""
    p_a = success_a / n_a
    p_b = success_b / n_b
    pooled = (success_a + success_b) / (n_a + n_b)
    standard_error = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    if standard_error == 0:
        return 0.0, 1.0
    z = (p_b - p_a) / standard_error
    p_value = 2 * (1 - normal_cdf(abs(z)))
    return z, p_value


def difference_confidence_interval(success_a, n_a, success_b, n_b,
                                   confidence=0.95):
    """Wald interval for (rate B - rate A)."""
    p_a, p_b = success_a / n_a, success_b / n_b
    z_critical = {0.90: 1.645, 0.95: 1.960, 0.99: 2.576}[confidence]
    standard_error = math.sqrt(p_a * (1 - p_a) / n_a
                               + p_b * (1 - p_b) / n_b)
    difference = p_b - p_a
    margin = z_critical * standard_error
    return difference - margin, difference + margin


def cohens_h(p_a, p_b):
    """Effect size for two proportions (0.2 small, 0.5 medium)."""
    return 2 * math.asin(math.sqrt(p_b)) - 2 * math.asin(math.sqrt(p_a))


def required_sample_size(baseline_rate, minimum_effect,
                         power=0.80, alpha=0.05):
    """Users per group to detect an absolute lift with given power."""
    z_alpha = 1.960 if alpha == 0.05 else 2.576
    z_power = {0.80: 0.842, 0.90: 1.282}[power]
    p_a = baseline_rate
    p_b = baseline_rate + minimum_effect
    pooled = (p_a + p_b) / 2
    numerator = (z_alpha * math.sqrt(2 * pooled * (1 - pooled))
                 + z_power * math.sqrt(p_a * (1 - p_a)
                                       + p_b * (1 - p_b))) ** 2
    return math.ceil(numerator / minimum_effect ** 2)


def analyse(name, success_a, n_a, success_b, n_b):
    """Print a full report for one experiment."""
    p_a, p_b = success_a / n_a, success_b / n_b
    z, p_value = two_proportion_ztest(success_a, n_a, success_b, n_b)
    low, high = difference_confidence_interval(success_a, n_a,
                                               success_b, n_b)
    uplift = (p_b - p_a) / p_a * 100 if p_a else 0.0
    verdict = "SIGNIFICANT" if p_value < 0.05 else "not significant"
    print(f"\n{name}")
    print(f"  control: {success_a}/{n_a} = {p_a:.2%}")
    print(f"  variant: {success_b}/{n_b} = {p_b:.2%}")
    print(f"  difference {p_b - p_a:+.2%} (95% CI {low:+.2%} to {high:+.2%}), "
          f"relative uplift {uplift:+.1f}%")
    print(f"  z = {z:.2f}, p = {p_value:.4f} -> {verdict} at 5% level")
    print(f"  Cohen's h effect size = {cohens_h(p_a, p_b):.3f}")


def main():
    print("A/B Test Significance Calculator")
    print("=" * 40)
    analyse("Checkout button colour", 420, 5000, 485, 5000)
    analyse("New headline (small sample)", 18, 300, 24, 300)
    analyse("Pricing page redesign", 1250, 20000, 1310, 20000)
    print("\nSample-size planning (per group, 80% power):")
    for baseline, effect in ((0.08, 0.01), (0.08, 0.02), (0.20, 0.02)):
        needed = required_sample_size(baseline, effect)
        print(f"  baseline {baseline:.0%}, detect +{effect:.0%} lift "
              f"-> {needed:,} users per group")


if __name__ == "__main__":
    main()

#include "fisher_scoring_max_likelihood.hpp"

template <typename Model, typename Target>
double FisherScoringMaximumLikelihood<Model, Target>::log_likelihood(const ParameterVector &x) {
    model_.set_parameters(x);

    target_.update();

    return target_.log_likelihood();
}

template <typename Model, typename Target>
ParameterVector FisherScoringMaximumLikelihood<Model, Target>::score(const ParameterVector &x) {
    model_.set_parameters(x);

    target_.update();

    return target_.first_derivatives();
}

template <typename Model, typename Target>
std::pair<ParameterVector, FisherMatrix>
FisherScoringMaximumLikelihood<Model, Target>::score_and_fisher_information(const ParameterVector &x) {
    model_.set_parameters(x);

    target_.update();

    return {target_.first_derivatives(), target_.fisher_information()};
}

template <typename Model, typename Target>
ParameterVector FisherScoringMaximumLikelihood<Model, Target>::solve_update_equation(
  const ParameterVector &S,
  const FisherMatrix &I) const {
    Eigen::LDLT<FisherMatrix> ldlt(I);
    if (ldlt.info() != Eigen::Success) {
        throw std::runtime_error("Failed to compute decomposition");
    }
    ParameterVector p = ldlt.solve(S);

    if (ldlt.info() != Eigen::Success) {
        throw std::runtime_error("Failed to solve update equation");
    }

    return p;
}

template <typename Model, typename Target>
double FisherScoringMaximumLikelihood<Model, Target>::line_search(const ParameterVector &x,
                                                   const ParameterVector &p,
                                                   double tau,
                                                   double delta) {
    const double fa = -log_likelihood(x);

    const double min_delta = tolerance_ / std::max(1.0, p.norm());

    while (delta > min_delta) {
        try {
            const double fb = -log_likelihood(x + delta * p);

            if (fb <= fa) {
                return delta;
            }

        } catch (...) {
        }

        delta *= tau;
    }

    return 0.0;
}

template <typename Model, typename Target>
ParameterVector FisherScoringMaximumLikelihood<Model, Target>::gradient_search(
  const ParameterVector &x) {
    const ParameterVector g = score(x);

    double alpha = line_search(x, g);

    return x + alpha * g;
}

template <typename Model, typename Target>
bool FisherScoringMaximumLikelihood<Model, Target>::test_LL_convergence() const {
    if (history_.size() < 2) {
        return false;
    }

    const double l1 = history_[history_.size() - 1].log_likelihood;

    const double l2 = history_[history_.size() - 2].log_likelihood;

    return std::abs(l1 - l2) < ll_tolerance_;
}

template <typename Model, typename Target>
void FisherScoringMaximumLikelihood<Model, Target>::callback(const ParameterVector &x) {
    model_.set_parameters(x);

    target_.update();

    RefinementStep step;

    step.parameters = x;

    step.log_likelihood = target_.log_likelihood();

    step.mse = target_.mse();

    history_.push_back(std::move(step));
}

template <typename Model, typename Target>
void FisherScoringMaximumLikelihood<Model, Target>::solve() {
    ParameterVector x = parameters_;

    for (std::size_t iter = 0; iter < max_iter_; ++iter) {
        auto [S, I] = score_and_fisher_information(x);

        if (!I.allFinite()) {
            throw std::runtime_error("Fisher matrix contains NaNs/Infs");
        }

        if (!S.allFinite()) {
            throw std::runtime_error("Score vector contains NaNs/Infs");
        }

        ParameterVector p = solve_update_equation(S, I);

        double delta = line_search(x, p);

        ParameterVector x_new;

        if (delta > 0.0) {
            x_new = x + delta * p;
        } else {
            x_new = gradient_search(x);
        }

        callback(x_new);

        if ((x_new - x).norm() < tolerance_) {
            x = x_new;
            break;
        }

        if (test_LL_convergence()) {
            x = x_new;
            break;
        }

        x = x_new;
    }

    parameters_ = x;

    model_.set_parameters(parameters_);

    target_.update();
}

template class FisherScoringMaximumLikelihood<
    SSXCrystalModel,
    MaximumLikelihoodTarget>;

template class FisherScoringMaximumLikelihood<
    SSXCrystalModelRefineCrystal,
    MaximumLikelihoodTargetRefineCrystal>;
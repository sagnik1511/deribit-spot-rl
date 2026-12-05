"""Registered observation and action formats for portfolio policies."""

import numpy as np

from .portfolio import action_weights

DEFAULT_ALPHA = "alpha-spot-portfolio-v1"


class SpotPortfolioV1:
    def spaces(self, assets, settings):
        from gymnasium.spaces import Box

        return (Box(-10, 10, (7 * assets + 1,), dtype=np.float32),
                Box(-1, 1, (assets + 1,), dtype=np.float32))

    def observation(self, portfolio, interval, *, terminal=False):
        if terminal:
            return np.concatenate([interval.features, portfolio.weights(interval.close)])
        return portfolio.observation(interval)

    def targets(self, action, settings):
        return action_weights(action, settings.max_weight)


class SpotMultiQuoteV1(SpotPortfolioV1):
    def spaces(self, assets, settings):
        from gymnasium.spaces import Box

        if settings.cash is None:
            raise ValueError("alpha-spot-multi-quote-v1 requires [cash].")
        return (Box(-10, 10, (7 * assets + len(settings.cash.rates),), dtype=np.float32),
                Box(-1, 1, (assets + 1,), dtype=np.float32))

    def observation(self, portfolio, interval, *, terminal=False):
        market = interval.close if terminal else interval.decision
        currencies = tuple(sorted(portfolio.balances))
        return np.concatenate([interval.features, portfolio.weights(market, currencies)])


MULTI_QUOTE_ALPHA = "alpha-spot-multi-quote-v1"
ALPHAS = {DEFAULT_ALPHA: SpotPortfolioV1(), MULTI_QUOTE_ALPHA: SpotMultiQuoteV1()}


def get_alpha(key):
    if not isinstance(key, str) or key not in ALPHAS:
        raise ValueError(f"Unknown alpha {key!r}. Registered alphas: {', '.join(ALPHAS)}.")
    return ALPHAS[key]

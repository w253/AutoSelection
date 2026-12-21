from recipe_sandbox.surrogate.model import ANOVARegressor


class FeedbackSurrogate(ANOVARegressor):
    def _encode_operator(self, operator_name, params):
        if operator_name in {"historical_loss_filter", "historical_reward_filter"}:
            return (
                [1.0, float(params["fraction"]), float(params["descending"])]
                if params
                else [0.0, 0.0, 0.0]
            )
        return super()._encode_operator(operator_name, params)

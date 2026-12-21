import os

from recipe_sandbox.autoselection_vl.benchmarks.spec import resolve_callable
from recipe_sandbox.autoselection_vl.training.reward import user_rewards
from recipe_sandbox.autoselection_vl.training.reward_feedback import record_rewards
from swift.rewards import ORM, orms


class UserReward(ORM):
    def __call__(self, completions, channel, **kwargs):
        fn = resolve_callable(os.environ["AUTOSELECTION_VL_REWARD_FUNCTION"])
        rewards = user_rewards(fn, completions, channel, **kwargs)
        record_rewards(channel, rewards)
        return rewards


orms["autoselection_vl_user_reward"] = UserReward

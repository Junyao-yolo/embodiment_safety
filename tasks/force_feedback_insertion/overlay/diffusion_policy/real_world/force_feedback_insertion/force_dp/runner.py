from diffusion_policy.env_runner.base_image_runner import BaseImageRunner


class OfflineRunner(BaseImageRunner):
    def run(self, policy):
        return {}

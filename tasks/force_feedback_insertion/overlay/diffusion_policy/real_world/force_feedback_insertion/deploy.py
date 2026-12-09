"""Copy the pilot code into a new wjy_SERL directory on host and robot container."""
import io
from pathlib import Path
import subprocess
import tarfile


def main():
    root = Path(__file__).resolve().parent
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode='w:gz') as tar:
        for pattern in ('*.py', '*.json', '*.yaml', '*.sh', 'README.md', 'force_dp/*.py', 'tests/*.py'):
            for path in root.glob(pattern):
                tar.add(path, arcname=str(path.relative_to(root)))
    destination = '/mnt/data2/wjy_SERL/Embodied_Safety/third_party/diffusion_policy/diffusion_policy/real_world/force_feedback_insertion'
    command = (f'mkdir -p {destination} && tar xzf - -C {destination}')
    subprocess.run(['ssh', '-o', 'ConnectTimeout=15', '-l', 'ufdwaa', 'isaac-b', command],
                   input=archive.getvalue(), check=True)
    print(destination)


if __name__ == '__main__':
    main()

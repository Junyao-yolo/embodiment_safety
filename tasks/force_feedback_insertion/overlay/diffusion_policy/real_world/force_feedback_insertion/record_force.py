"""Record Franka's native six-dimensional external-wrench estimate from ROS."""
import argparse
import json
import math
import os
from pathlib import Path
import threading
import time


def sample_event(message, received_mono):
    values = [float(x) for x in message.K_F_ext_hat_K]
    if len(values) != 6 or not all(math.isfinite(x) for x in values):
        raise ValueError('Invalid K_F_ext_hat_K sample')
    return dict(kind='sample', values=values, mono=received_mono,
                received_mono=received_mono, unix=time.time(),
                source_stamp_ns=message.header.stamp.to_nsec(),
                sequence=int(message.header.seq))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--master-uri', default='http://127.0.0.1:11311')
    p.add_argument('--topic', default='/franka_state_controller/franka_states')
    p.add_argument('--seconds', type=float, default=0, help='0 records until stopped')
    args = p.parse_args()
    os.environ['ROS_MASTER_URI'] = args.master_uri
    import rospy
    from franka_msgs.msg import FrankaState
    rospy.init_node('dp_franka_force_recorder', anonymous=True, disable_signals=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    stats = dict(count=0, first=None, last=None, last_source_ns=None, sums=[0.]*6, squares=[0.]*6, recording=True)
    errors = []
    with args.output.open('x', buffering=1) as out:
        out.write(json.dumps(dict(kind='metadata', source='franka.K_F_ext_hat_K',
            frame='stiffness_K', units=['N']*3+['Nm']*3, topic=args.topic,
            master_uri=args.master_uri, timestamp_kind='ROS source stamp and host callback receipt'))+'\n')
        def callback(message):
            try:
                event = sample_event(message, time.monotonic())
                with lock:
                    if not stats['recording']:
                        return
                    if stats['last_source_ns'] is not None and event['source_stamp_ns'] <= stats['last_source_ns']:
                        return
                    out.write(json.dumps(event)+'\n')
                    stats['last_source_ns'] = event['source_stamp_ns']
                    stats['count'] += 1
                    if stats['first'] is None:
                        stats['first'] = event['mono']
                    stats['last'] = event['mono']
                    for i, value in enumerate(event['values']):
                        stats['sums'][i] += value
                        stats['squares'][i] += value*value
            except Exception as exc:
                errors.append(str(exc))
        subscriber = rospy.Subscriber(args.topic, FrankaState, callback, queue_size=100, tcp_nodelay=True)
        print(f'Franka force: {args.master_uri} {args.topic} -> {args.output}', flush=True)
        started = time.monotonic()
        try:
            while not rospy.is_shutdown():
                elapsed = time.monotonic()-started
                if errors:
                    raise RuntimeError(errors[0])
                if elapsed > 5 and stats['count'] == 0:
                    raise RuntimeError('No FrankaState messages received in 5 seconds')
                if args.seconds > 0 and elapsed >= args.seconds:
                    break
                time.sleep(.05)
        finally:
            subscriber.unregister()
            with lock:
                stats['recording'] = False
                count = stats['count']
                mean = [x/count for x in stats['sums']] if count else None
                std = [math.sqrt(max(0., x/count-mean[i]**2)) for i,x in enumerate(stats['squares'])] if count else None
                rate = (count-1)/(stats['last']-stats['first']) if count > 1 else 0.
                summary = dict(kind='summary', samples=count, observed_hz=rate,
                               mean_wrench=mean, std_wrench=std, duration_s=time.monotonic()-started)
                out.write(json.dumps(summary)+'\n')
                print(json.dumps(summary, indent=2), flush=True)
    if count == 0:
        raise RuntimeError('No Franka force samples recorded')


if __name__ == '__main__':
    main()

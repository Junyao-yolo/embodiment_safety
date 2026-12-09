"""Local binary messages between the DP and robot Python environments."""
import pickle
import struct
import numpy as np


def encode(value):
    if isinstance(value, np.ndarray):
        return {'__ndarray__': value.tobytes(), 'dtype': value.dtype.str, 'shape': value.shape}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(encode(item) for item in value)
    return value


def decode(value):
    if isinstance(value, dict):
        if '__ndarray__' in value:
            return np.frombuffer(value['__ndarray__'], dtype=value['dtype']).reshape(value['shape'])
        return {key: decode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(decode(item) for item in value)
    return value


def send(sock, value):
    payload = pickle.dumps(encode(value), protocol=4)
    sock.sendall(struct.pack('!Q', len(payload)) + payload)


def receive(sock):
    def read(size):
        chunks = []
        while size:
            chunk = sock.recv(size)
            if not chunk:
                raise EOFError('Policy connection closed')
            chunks.append(chunk)
            size -= len(chunk)
        return b''.join(chunks)
    size = struct.unpack('!Q', read(8))[0]
    return decode(pickle.loads(read(size)))

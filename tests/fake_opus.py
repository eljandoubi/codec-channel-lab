from types import SimpleNamespace

import numpy as np

LOOKAHEAD = 104
HEADER = 0x7A
MARKER = 1000
PACKET_BYTES = 1 + 2 * 640


class FakeOpusError(Exception):
    pass


def make_fake_lib(reported_lookahead=LOOKAHEAD):
    """A lossless stand-in for opuslib whose decoder delays the audio by LOOKAHEAD."""
    # a packet is a header byte and the PCM samples; an empty packet decodes to a
    # block of MARKER and a packet with another header is refused
    log = SimpleNamespace(encoders=[], decoders=[])

    class Encoder:
        lookahead = reported_lookahead
        inband_fec = 0
        dtx = 0

        def __init__(self, fs, channels, application):
            self.fs, self.channels, self.application = fs, channels, application
            self.bitrate = self.vbr = self.complexity = None
            log.encoders.append(self)

        def encode(self, pcm, frame_size):
            assert len(pcm) == 2 * frame_size
            return bytes([HEADER]) + pcm

    class Decoder:
        def __init__(self, fs, channels):
            self.fs, self.channels = fs, channels
            self.tail = np.zeros(LOOKAHEAD, dtype=np.int16)
            self.calls = []
            log.decoders.append(self)

        def decode(self, data, frame_size):
            self.calls.append(len(data))
            if len(data) == 0:
                pcm = np.full(frame_size, MARKER, dtype=np.int16)
            elif data[0] != HEADER:
                raise FakeOpusError("invalid packet")
            else:
                pcm = np.frombuffer(data[1:], dtype=np.int16)
            joined = np.concatenate([self.tail, pcm])
            self.tail = joined[frame_size:]
            return joined[:frame_size].tobytes()

    return SimpleNamespace(
        Encoder=Encoder,
        Decoder=Decoder,
        OpusError=FakeOpusError,
        APPLICATION_VOIP=2048,
        log=log,
    )

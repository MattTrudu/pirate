"""Lazy observation input and exact timing/pointing projection for offline search."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from .OfflineSearchInput import _integer


def observation_clock(first_bin_unix_ns_twice, sample_ns, native_tick_ns=1):
    """Map bin centres to an exact, explicitly observation-local left-edge clock."""
    sample_ns = _integer(sample_ns, 'sample_ns', 1)
    centre = _integer(first_bin_unix_ns_twice, 'time_unix_ns_twice')
    edge_twice = centre - sample_ns
    if edge_twice % 2:
        raise ValueError("PIRATE's integer-nanosecond clock cannot represent the observation's first-bin left edge")
    edge = edge_twice // 2
    if not -(2**63) <= edge < 2**63 or sample_ns >= 2**63:
        raise ValueError("Observation timing exceeds PIRATE's signed int64 clock representation")
    tick = _integer(native_tick_ns, 'dt_ns_per_seq', 1)
    if sample_ns % tick:
        tick = 1
    return {'unix_ns_at_seq_0': edge, 'dt_ns_per_seq': tick,
            'seq_per_frb_time_sample': sample_ns // tick}


class ObservationSource:
    """Read-only bounded ASDF access; no intensity normalization or GPU state."""
    def __init__(self, filename):
        try:
            from intensity_search_tools.io.pirate_asdf import PirateObservation
        except ImportError as exc:
            raise ImportError("Offline observation search requires intensity-search-tools (Python namespace intensity_search_tools)") from exc
        self.filename = str(Path(filename).resolve())
        self.observation = PirateObservation(self.filename)
        try:
            self.header = self.observation.metadata
            self.beam_ids = tuple(int(value) for value in self.observation.beam_ids)
            self.beams = {int(beam['beam_id']): beam for beam in self.header['beams']}
            self.ntime = int(self.observation.ntime_unpadded)
            self.nfreq = int(self.observation.nfreq)
            self.sample_ns = int(self.observation.sample_ns)
            self.time_unix_ns_twice = int(self.header['time_unix_ns_twice'])
            self.clock = observation_clock(self.time_unix_ns_twice, self.sample_ns,
                                             self.header['xengine_metadata'].get('dt_ns_per_seq', 1))
            self._pointing_interval = None
            self._pointing_records = None
        except BaseException:
            self.observation.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.observation.close()

    def pointings(self, start=0, count=1):
        start = _integer(start, 'start')
        count = _integer(count, 'count', 1)
        if start + count > self.ntime:
            raise ValueError('Pointing interval lies outside the real observation')
        interval = (start, count)
        if interval != self._pointing_interval:
            midpoint_twice = self.time_unix_ns_twice + (2 * start + count - 1) * self.sample_ns
            self._pointing_records = self.observation.pointings_at(midpoint_twice)
            self._pointing_interval = interval
        # Keep only one interval's metadata, and never expose the cached records
        # to accidental caller mutation. This also avoids repeating Astropy work
        # for every beam when maps from one processing chunk are saved.
        return deepcopy(self._pointing_records)

    def metadata_dict(self, beam_ids, start=0, count=1):
        """Resolve each beam's fixed/tracking pointing at the interval midpoint."""
        ids = tuple(int(value) for value in beam_ids)
        if not ids or len(set(ids)) != len(ids) or any(value not in self.beams for value in ids):
            raise ValueError('Select distinct real beam IDs from the observation')
        resolved = {int(beam['beam_id']): beam for beam in self.pointings(start, count)}
        metadata = deepcopy(self.header['xengine_metadata'])
        metadata.update(version=2, freq_channels=[], beam_ids=list(ids), **self.clock)
        metadata['beam_positions_x'] = [float(resolved[value]['beam_position_x']) for value in ids]
        metadata['beam_positions_y'] = [float(resolved[value]['beam_position_y']) for value in ids]
        return metadata

    def metadata(self, beam_ids, start=0, count=1):
        import yaml
        from .core import XEngineMetadata
        return XEngineMetadata.from_yaml_string(yaml.safe_dump(self.metadata_dict(beam_ids, start, count)))

    def frame_view(self, beam_id, chunk_index, nt_in):
        chunk_index = _integer(chunk_index, 'chunk_index')
        nt_in = _integer(nt_in, 'nt_in', 1)
        start = chunk_index * nt_in
        resolved = {int(beam['beam_id']): beam for beam in self.pointings(start, nt_in)}
        return SimpleNamespace(
            beam_id=int(beam_id), time_chunk_index=chunk_index,
            metadata=self.metadata([beam_id], start, nt_in),
            observation_metadata={
                'filename': self.filename, 'ntime_unpadded': self.ntime,
                'ntime_stored': int(self.observation.ntime_stored),
                'total_input_chunks': self.ntime // nt_in, 'chunk_samples': nt_in,
                'first_bin_unix_ns_twice': self.time_unix_ns_twice,
                'sample_ns': self.sample_ns,
                'beam': deepcopy(resolved[int(beam_id)]),
                'processing': deepcopy(self.header.get('processing', {})),
                'sequence_clock': 'observation_local_bin_edges',
                'original_xengine_metadata': deepcopy(self.header['xengine_metadata']),
            })

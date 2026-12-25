"""Triple extraction in the compact ``T|PREDICATE|object|label|k=v;...`` format.

The subject is always the company ticker; role, file_date and chunk_id are stamped from known
values, never taken from the model. Truncated chunks are split in half and re-extracted at the
same budget (split-and-retry) so tail triples are never silently dropped.
"""
from __future__ import annotations



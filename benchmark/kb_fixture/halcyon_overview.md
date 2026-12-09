# Project Halcyon: platform overview

_Synthetic benchmark fixture. The Larkfield Institute and Project Halcyon are fictional._

Project Halcyon is the Larkfield Institute's long-term archival data platform. It stores
research datasets that must remain readable for at least twenty years.

## Launch

Halcyon entered production on 14 March 2025, after an eight-month pilot.

## Storage design

Halcyon stores every object with Reed-Solomon erasure coding, using 10 data shards and
4 parity shards per stripe. Any 10 of the 14 shards are enough to rebuild an object, so a
stripe survives the loss of up to 4 shards.

## Regions

Halcyon runs in three regions: Oslo, Nairobi and Montreal. Each object is placed in two of
the three regions.

## Budget

The approved operating budget for Halcyon is 182,500 USD per quarter.

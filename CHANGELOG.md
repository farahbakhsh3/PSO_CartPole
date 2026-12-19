# Changelog

## [Unreleased]

### Fixed
- Give each PSO particle its own state and copy personal/global best positions to prevent swarm members from aliasing the same mutable arrays.

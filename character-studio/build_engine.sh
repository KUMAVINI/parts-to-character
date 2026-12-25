#!/bin/sh
# Builds the Rust engine (crates/sculta-image) and copies it to character-studio/bin. Needs Rust: https://rustup.rs
set -e
cd "$(dirname "$0")"
cargo build --release -p sculta-image --manifest-path ../Cargo.toml
mkdir -p bin
cp ../target/release/libsculta_image.* bin/

import struct
from dataclasses import dataclass

from fastapi import HTTPException, UploadFile, status

CHUNK_READ_SIZE = 64 * 1024  # 64 KB


@dataclass(frozen=True)
class ValidatedWavAudio:
    raw_bytes: bytes
    sample_rate: int
    channels: int
    bits_per_sample: int
    duration_sec: float


def parse_and_validate_wav_bytes(
    data: bytes,
    min_bytes: int = 1024,
    max_bytes: int = 5 * 1024 * 1024,
) -> ValidatedWavAudio:
    """Validates RIFF/WAVE structure, size bounds, and estimates audio duration."""
    size = len(data)
    if size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )
    if size > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Audio file exceeds the maximum allowed size of {max_bytes} bytes.",
        )
    if size < min_bytes or size < 44:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Audio recording is too short or incomplete.",
        )

    if data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid audio format. Expected uncompressed RIFF/WAVE (.wav) audio.",
        )

    offset = 12
    sample_rate = 0
    channels = 0
    bits_per_sample = 0
    byte_rate = 0
    data_chunk_bytes = 0
    found_fmt = False
    found_data = False

    while offset + 8 <= size:
        chunk_id = data[offset : offset + 4]
        (chunk_size,) = struct.unpack_from("<I", data, offset + 4)
        chunk_body_start = offset + 8

        if chunk_body_start > size:
            break

        if chunk_id == b"fmt ":
            if chunk_size < 16 or chunk_body_start + 16 > size:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Corrupted WAV fmt header.",
                )
            audio_format, channels, sample_rate, byte_rate, _, bits_per_sample = (
                struct.unpack_from("<HHIIHH", data, chunk_body_start)
            )
            if audio_format not in (1, 3):  # 1 = PCM, 3 = IEEE float
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Unsupported WAV encoding. Expected PCM or IEEE float WAV.",
                )
            if channels < 1 or channels > 2 or sample_rate < 8000 or sample_rate > 96000:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Unsupported WAV channel count or sample rate.",
                )
            found_fmt = True

        elif chunk_id == b"data":
            available = max(0, size - chunk_body_start)
            data_chunk_bytes = min(chunk_size, available)
            found_data = True
            break

        # WAV chunks are word-aligned (padded to even byte boundary)
        advance = chunk_size + (chunk_size % 2)
        offset = chunk_body_start + advance

    if not found_fmt or not found_data or data_chunk_bytes <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or corrupted WAV audio payload.",
        )

    effective_byte_rate = (
        byte_rate
        if byte_rate > 0
        else max(1, sample_rate * channels * max(1, bits_per_sample // 8))
    )
    duration_sec = round(data_chunk_bytes / float(effective_byte_rate), 2)
    if duration_sec < 0.25:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Audio recording is shorter than 0.25 seconds.",
        )

    return ValidatedWavAudio(
        raw_bytes=data,
        sample_rate=sample_rate,
        channels=channels,
        bits_per_sample=bits_per_sample,
        duration_sec=duration_sec,
    )


async def read_and_validate_wav_upload(
    upload_file: UploadFile,
    min_bytes: int,
    max_bytes: int,
) -> ValidatedWavAudio:
    """Streams an UploadFile with a hard upper byte bound and guarantees file handle cleanup."""
    buffer = bytearray()
    try:
        while True:
            chunk = await upload_file.read(CHUNK_READ_SIZE)
            if not chunk:
                break
            buffer.extend(chunk)
            if len(buffer) > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Audio file exceeds the maximum allowed size of {max_bytes} bytes.",
                )
    finally:
        await upload_file.close()

    return parse_and_validate_wav_bytes(
        bytes(buffer), min_bytes=min_bytes, max_bytes=max_bytes
    )

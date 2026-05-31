package com.example.wear.Prediction;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;

public final class InferenceBinary {
    private static final byte[] MAGIC = new byte[]{'S','F','N','1'};

    // v1 = single accel window
    private static final byte VERSION_SINGLE = 1;

    // v2 = batch of accel windows
    private static final byte VERSION_BATCH = 2;

    private static final float SCALE = 1000.0f;

    // 128 samples * 3 accel axes
    private static final int COUNT = 128 * 3;

    // Header:
    // MAGIC(4) + VERSION(1) + FLAGS(1) + RESERVED(2)
    // + TS_MS(8) + FS_HZ(4) + UUID_LEN(1)
    private static final int FIXED_HEADER_BYTES = 21;

    private static final ThreadLocal<ByteBuffer> TL_BUFFER = new ThreadLocal<>();

    private InferenceBinary() {}

    private static short clampToI16(int v) {
        if (v > 32767) return 32767;
        if (v < -32768) return -32768;
        return (short) v;
    }

    private static ByteBuffer getBuffer(int sizeBytes) {
        ByteBuffer bb = TL_BUFFER.get();
        if (bb == null || bb.capacity() < sizeBytes) {
            bb = ByteBuffer.allocate(sizeBytes).order(ByteOrder.BIG_ENDIAN);
            TL_BUFFER.set(bb);
        }
        bb.clear();
        bb.order(ByteOrder.BIG_ENDIAN);
        return bb;
    }

    /**
     * SFN1 v1: single accel-only window.
     *
     * Layout:
     * MAGIC(4) VERSION(1) FLAGS(1) RESERVED(2) TS_MS(8) FS_HZ(4)
     * UUID_LEN(1) UUID(uuidLen)
     * ACC_INT16[128*3]
     */
    public static byte[] encode(
            String uuid,
            long tsMillis,
            float fsHz,
            float[][] acc128x3
    ) {
        if (uuid == null) throw new NullPointerException("uuid is null");
        if (acc128x3 == null) throw new NullPointerException("acc128x3 is null");

        byte[] uuidBytes = uuid.getBytes(StandardCharsets.UTF_8);
        int uuidLen = Math.min(uuidBytes.length, 255);

        int headerBytes = FIXED_HEADER_BYTES + uuidLen;
        int bodyBytes = COUNT * 2;
        int totalBytes = headerBytes + bodyBytes;

        ByteBuffer bb = getBuffer(totalBytes);

        bb.put(MAGIC);
        bb.put(VERSION_SINGLE);

        byte flags = 0;
        flags |= 1; // bit0: accel int16 scaled
        bb.put(flags);

        bb.putShort((short) 0); // reserved
        bb.putLong(tsMillis);
        bb.putFloat(fsHz);

        bb.put((byte) uuidLen);
        bb.put(uuidBytes, 0, uuidLen);

        for (int t = 0; t < 128; t++) {
            bb.putShort(clampToI16(Math.round(acc128x3[t][0] * SCALE)));
            bb.putShort(clampToI16(Math.round(acc128x3[t][1] * SCALE)));
            bb.putShort(clampToI16(Math.round(acc128x3[t][2] * SCALE)));
        }

        byte[] out = new byte[totalBytes];
        bb.flip();
        bb.get(out);
        return out;
    }

    /**
     * SFN1 v2: batch of accel-only windows.
     *
     * Layout:
     * MAGIC(4) VERSION(1=2) FLAGS(1) RESERVED(2) TS_MS(8) FS_HZ(4)
     * UUID_LEN(1) UUID(uuidLen)
     * WINDOW_COUNT(1) LOW_MOVE_MASK(2)
     * repeated W times:
     *   ACC_INT16[128*3]
     *
     * lowMoveMask bit i = 1 means window i is low movement.
     */
    public static byte[] encodeBatch(
            String uuid,
            long tsMillis,
            float fsHz,
            float[][][] accW128x3,
            int windowCount,
            int lowMoveMask
    ) {
        if (uuid == null) throw new NullPointerException("uuid is null");
        if (accW128x3 == null) throw new NullPointerException("acc batch is null");
        if (windowCount <= 0) throw new IllegalArgumentException("windowCount must be > 0");
        if (windowCount > 16) throw new IllegalArgumentException("windowCount > 16 not supported");

        byte[] uuidBytes = uuid.getBytes(StandardCharsets.UTF_8);
        int uuidLen = Math.min(uuidBytes.length, 255);

        int extraBatchHeaderBytes = 1 + 2; // W + lowMoveMask
        int headerBytes = FIXED_HEADER_BYTES + uuidLen + extraBatchHeaderBytes;
        int perWindowBytes = COUNT * 2;
        int bodyBytes = windowCount * perWindowBytes;
        int totalBytes = headerBytes + bodyBytes;

        ByteBuffer bb = getBuffer(totalBytes);

        bb.put(MAGIC);
        bb.put(VERSION_BATCH);

        byte flags = 0;
        flags |= 1; // bit0: accel int16 scaled
        bb.put(flags);

        bb.putShort((short) 0);
        bb.putLong(tsMillis);
        bb.putFloat(fsHz);

        bb.put((byte) uuidLen);
        bb.put(uuidBytes, 0, uuidLen);

        bb.put((byte) windowCount);
        bb.putShort((short) (lowMoveMask & 0xFFFF));

        for (int w = 0; w < windowCount; w++) {
            for (int t = 0; t < 128; t++) {
                bb.putShort(clampToI16(Math.round(accW128x3[w][t][0] * SCALE)));
                bb.putShort(clampToI16(Math.round(accW128x3[w][t][1] * SCALE)));
                bb.putShort(clampToI16(Math.round(accW128x3[w][t][2] * SCALE)));
            }
        }

        byte[] out = new byte[totalBytes];
        bb.flip();
        bb.get(out);
        return out;
    }
}
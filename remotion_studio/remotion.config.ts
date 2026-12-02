import {Config} from '@remotion/cli/config';

// Strict D:\ Containment & Local Chrome Configuration (Zero 200MB Browser Download to C:\)
Config.setBrowserExecutable('C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe');
Config.setVideoImageFormat('jpeg');
Config.setJpegQuality(94);
Config.setOverwriteOutput(true);
Config.setPixelFormat('yuv420p');
Config.setCodec('h264');

import { GLSceneDef } from "../../gl/engine";
import { BOOTH } from "./booth";
import { MACHINE } from "./machine";
import { MAN } from "./man";
import { TABLE } from "./table";

/** The opening of the PlayStation video, made again. */
export const GL_SCENES: GLSceneDef[] = [MACHINE, BOOTH, MAN, TABLE];
